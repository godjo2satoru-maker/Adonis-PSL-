import base64
import gc
import hashlib
import html
import io
import itertools
import math
import os
import queue
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont, ImageOps
import requests
import telebot
from telebot.types import (
    BotCommand,
    BotCommandScopeChat,
    BotCommandScopeDefault,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LabeledPrice,
)

from adonis_config import (
    SCALE_MAX,
    build_adult_prompt,
    calibrate_single_score,
    category_by_score,
    compute_geometry_biometric_score,
    evaluate_mediapipe_metrics,
    get_gender_config,
    get_growth_plan_prompt,
    get_profile_prompt,
    get_scale_html,
    get_visual_prop_specs,
    is_female_hash,
    is_profile_hash,
    is_valid_photo_hash,
    make_photo_hash,
    normalize_archetype,
    normalize_gender,
)
from adonis_features import (
    CryptoInvoicePoller,
    CryptoPayClient,
    compute_battle_result,
    deserialize_metrics,
    extract_metrics_fallback,
    render_battle_card,
    render_share_card,
    serialize_metrics,
)

Image.MAX_IMAGE_PIXELS = 25_000_000

try:
    import numpy as np
except ImportError:
    np = None

try:
    import mediapipe as mp
except ImportError:
    mp = None


def _load_dotenv(filepath=".env"):
    full_path = os.path.join(os.getcwd(), filepath)
    if not os.path.isfile(full_path):
        return
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith(chr(35)) or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
    except Exception as e:
        print(f"[ENV] Не удалось прочитать {filepath}: {e}")


_load_dotenv()


def _resolve_db_path():
    env_path = os.getenv("DB_PATH", "").strip()
    if env_path:
        parent = os.path.dirname(os.path.abspath(env_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        return env_path

    data_dir = os.getenv("DATA_DIR", "").strip()
    if not data_dir and os.path.isdir("/app/data"):
        data_dir = "/app/data"
    elif not data_dir and os.path.isdir("/app"):
        try:
            os.makedirs("/app/data", exist_ok=True)
            if os.path.isdir("/app/data"):
                data_dir = "/app/data"
        except OSError:
            data_dir = ""

    if data_dir:
        os.makedirs(data_dir, exist_ok=True)
        target = os.path.join(data_dir, "looksmax_bot.db")
        legacy = os.path.join(os.getcwd(), "looksmax_bot.db")
        if (
            not os.path.isfile(target)
            and os.path.isfile(legacy)
            and os.path.abspath(legacy) != os.path.abspath(target)
        ):
            try:
                src = sqlite3.connect(legacy, timeout=20)
                dst = sqlite3.connect(target, timeout=20)
                src.backup(dst)
                dst.close()
                src.close()
                print(f"[DB] База перенесена из {legacy} в постоянное хранилище {target}")
            except Exception as mig_err:
                print(f"[DB] Не удалось перенести старую БД: {mig_err}")
        return target

    return os.path.join(os.getcwd(), "looksmax_bot.db")


_ENV_KEYS = os.getenv("GEMINI_API_KEYS", "").strip()
API_KEYS = [k.strip() for k in _ENV_KEYS.split(",") if k.strip()]

GEMINI_BASE_URL = (
    os.getenv("GEMINI_BASE_URL", "https://adonis-bot.godjo2satoru.workers.dev")
    .strip()
    .rstrip("/")
)

DEFAULT_MODELS = ["gemini-3.5-flash-lite"]
PRESET_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
]

_ENV_MODELS = os.getenv("GEMINI_MODELS", "").strip()
_models_lock = threading.Lock()
_active_models = (
    [m.strip() for m in _ENV_MODELS.split(",") if m.strip()]
    if _ENV_MODELS
    else list(DEFAULT_MODELS)
)

_key_lock = threading.Lock()
_key_index = 0
_key_blocked_until = {}
_model_blocked_until = {}
_pair_blocked_until = {}

TELEGRAM_BOT_TOKEN = (
    os.getenv("BOT_TOKEN", "").strip()
    or os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
)

_ENV_ADMINS = os.getenv("ADMIN_IDS", "6484073364").strip() or "6484073364"
ADMIN_IDS = [
    int(x.strip())
    for x in _ENV_ADMINS.split(",")
    if x.strip().isdigit()
]

ADMIN_CONTACT = os.getenv("ADMIN_CONTACT", "").strip()

CRYPTOBOT_TOKEN = os.getenv("CRYPTOBOT_TOKEN", "").strip()
CRYPTOBOT_TESTNET = os.getenv("CRYPTOBOT_TESTNET", "0").strip().lower() in ("1", "true", "yes")
CRYPTO_INVOICE_TTL = 1800

crypto_client = CryptoPayClient(CRYPTOBOT_TOKEN, testnet=CRYPTOBOT_TESTNET)

_RAW_CHANNEL_ID = os.getenv("CHANNEL_ID", "").strip()
CHANNEL_URL = os.getenv("CHANNEL_URL", "").strip()
if CHANNEL_URL.lower().startswith("t.me/"):
    CHANNEL_URL = "https://" + CHANNEL_URL

if _RAW_CHANNEL_ID.lower().startswith(("https://t.me/", "http://t.me/", "t.me/")):
    _ch_slug = (
        re.split(r"t\.me/", _RAW_CHANNEL_ID, maxsplit=1, flags=re.IGNORECASE)[1]
        .strip("/")
        .split("?", 1)[0]
    )
    if _ch_slug.startswith("+") or _ch_slug.lower().startswith("joinchat"):
        print(
            "[ENV] ВНИМАНИЕ: в CHANNEL_ID указана invite-ссылка. "
            "Для приватного канала укажи числовой ID (-100...) в CHANNEL_ID, а ссылку — в CHANNEL_URL."
        )
        if not CHANNEL_URL:
            CHANNEL_URL = (
                "https://" + _RAW_CHANNEL_ID
                if _RAW_CHANNEL_ID.lower().startswith("t.me/")
                else _RAW_CHANNEL_ID
            )
        CHANNEL_ID = ""
    elif _ch_slug:
        CHANNEL_ID = f"@{_ch_slug}"
    else:
        CHANNEL_ID = ""
else:
    CHANNEL_ID = _RAW_CHANNEL_ID

CHANNEL_SUB_BONUS = 1

DEFAULT_FREE_LIMIT = 0
REFERRAL_BONUS = 0
PRO7_DAILY_LIMIT = 10
PRO30_DAILY_LIMIT = 15
PRO_LIFE_DAILY_LIMIT = 20
PRO7_DAYS = 7
PRO30_DAYS = 30
PRO180_DAYS = 180
PROFILE_WAIT_TTL = 1800
PROMO_WAIT_TTL = 600
BATTLE_WAIT_TTL = 900
RESTORE_WAIT_TTL = 600
SPONSOR_WAIT_TTL = 600
AUTO_BACKUP_INTERVAL = 86400
PRO_REMINDER_INTERVAL = 3600
PRO_REMINDER_WINDOW = 86400
BATTLE_SCAN_COST = 2

HIT_PLAN_IDS = {"pack15", "pro30"}

REF_MILESTONES = [
    (5, 1),
    (15, 7),
    (35, 30),
]

DEFAULT_PLANS = {
    "pack3": {
        "title": "⚡ 3 скана",
        "desc": "Пакет из 3 сканов внешности (не сгорают)",
        "stars": 45,
        "rub": 59,
        "type": "pack",
        "amount": 3,
        "daily_limit": 0,
        "sort_order": 5,
        "is_active": 1,
    },
    "pack5": {
        "title": "⚡ 5 сканов",
        "desc": "Пакет из 5 сканов внешности (не сгорают)",
        "stars": 75,
        "rub": 89,
        "type": "pack",
        "amount": 5,
        "daily_limit": 0,
        "sort_order": 10,
        "is_active": 1,
    },
    "pack15": {
        "title": "🔥 15 сканов",
        "desc": "Выгодный пакет из 15 сканов внешности (не сгорают)",
        "stars": 160,
        "rub": 199,
        "type": "pack",
        "amount": 15,
        "daily_limit": 0,
        "sort_order": 20,
        "is_active": 1,
    },
    "pack30": {
        "title": "💥 30 сканов",
        "desc": "Максимальный пакет из 30 сканов внешности (не сгорают)",
        "stars": 280,
        "rub": 349,
        "type": "pack",
        "amount": 30,
        "daily_limit": 0,
        "sort_order": 25,
        "is_active": 1,
    },
    "pro24h": {
        "title": "🔥 PRO на сутки",
        "desc": "До 10 сканов/день, анализ профиля, план роста и приоритет на 24 часа",
        "stars": 80,
        "rub": 99,
        "type": "pro_hours",
        "amount": 24,
        "daily_limit": 10,
        "sort_order": 28,
        "is_active": 1,
    },
    "pro7": {
        "title": "✨ PRO на неделю",
        "desc": f"До {PRO7_DAILY_LIMIT} сканов/день, анализ профиля, план роста и повышенный приоритет на {PRO7_DAYS} дней",
        "stars": 195,
        "rub": 249,
        "type": "pro7",
        "amount": PRO7_DAYS,
        "daily_limit": PRO7_DAILY_LIMIT,
        "sort_order": 30,
        "is_active": 1,
    },
    "pro14": {
        "title": "⚡ PRO 14 дней",
        "desc": "До 12 сканов/день, анализ профиля, план роста и приоритет на 14 дней",
        "stars": 280,
        "rub": 349,
        "type": "pro30",
        "amount": 14,
        "daily_limit": 12,
        "sort_order": 35,
        "is_active": 0,
    },
    "pro30": {
        "title": f"👑 PRO на {PRO30_DAYS} дней",
        "desc": f"До {PRO30_DAILY_LIMIT} сканов/день, анализ профиля, план роста и приоритет на {PRO30_DAYS} дней",
        "stars": 390,
        "rub": 490,
        "type": "pro30",
        "amount": PRO30_DAYS,
        "daily_limit": PRO30_DAILY_LIMIT,
        "sort_order": 40,
        "is_active": 1,
    },
    "pro180": {
        "title": "🌟 PRO на 6 месяцев",
        "desc": f"До {PRO30_DAILY_LIMIT} сканов/день, анализ профиля, план роста и приоритет на {PRO180_DAYS} дней",
        "stars": 790,
        "rub": 990,
        "type": "pro30",
        "amount": PRO180_DAYS,
        "daily_limit": PRO30_DAILY_LIMIT,
        "sort_order": 50,
        "is_active": 1,
    },
    "pro_life": {
        "title": "💎 PRO Навсегда",
        "desc": f"До {PRO_LIFE_DAILY_LIMIT} сканов/день, анализ профиля, топ-приоритет и все будущие функции",
        "stars": 1990,
        "rub": 2490,
        "type": "pro_life",
        "amount": 0,
        "daily_limit": PRO_LIFE_DAILY_LIMIT,
        "sort_order": 60,
        "is_active": 1,
    },
}

_plans_lock = threading.Lock()
PLANS = {k: dict(v) for k, v in DEFAULT_PLANS.items() if v.get("is_active", 1)}
_mods_lock = threading.Lock()
_moderators = set()
_sponsors_lock = threading.Lock()
_sponsors = []
_op_reward_lock = threading.Lock()
_op_reward = {
    "type": "scans",
    "value": CHANNEL_SUB_BONUS,
    "wave": 1,
}

MAX_IMAGE_FILE_SIZE = 15 * 1024 * 1024
MAX_DB_RESTORE_SIZE = 50 * 1024 * 1024
PHOTO_CACHE_LIMIT = 10000
SCAN_WORKERS = 3
MAX_SCAN_QUEUE_SIZE = 60

DB_PATH = _resolve_db_path()
_DB_DIR = os.path.dirname(os.path.abspath(DB_PATH)) or os.getcwd()

FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_MODEL_PATH = os.path.join(_DB_DIR, "face_landmarker.task")

if not TELEGRAM_BOT_TOKEN:
    raise SystemExit(
        "❌ Не задан BOT_TOKEN (или TELEGRAM_BOT_TOKEN). Укажи его в переменных окружения или файле .env."
    )
if not API_KEYS:
    raise SystemExit(
        "❌ Не задан GEMINI_API_KEYS. Укажи ключи через запятую в переменных окружения или файле .env."
    )

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN, num_threads=6)

_busy_users = set()
_busy_lock = threading.Lock()
_bot_username = None
_bot_username_lock = threading.Lock()
_admin_username_cache = None
_admin_username_lock = threading.Lock()
_awaiting_profile = {}
_profile_lock = threading.Lock()
_awaiting_battle = {}
_battle_lock = threading.Lock()
_battle_album_lock = threading.Lock()
_battle_album_buf = {}
_broadcast_state = {}
_broadcast_lock = threading.Lock()
_awaiting_model = set()
_awaiting_model_lock = threading.Lock()
_awaiting_promo = {}
_promo_wait_lock = threading.Lock()
_awaiting_restore = {}
_restore_lock = threading.Lock()
_awaiting_sponsor = {}
_sponsor_wait_lock = threading.Lock()
_db_maintenance_lock = threading.Lock()
_growth_busy = set()
_growth_busy_lock = threading.Lock()
_share_busy = set()
_share_busy_lock = threading.Lock()
_rerate_busy = set()
_rerate_busy_lock = threading.Lock()
_rate_lock = threading.Lock()
_rate_buckets = {}
_rate_last_prune = 0.0

_scan_queue = queue.PriorityQueue()
_scan_seq = itertools.count()

MSK_OFFSET_SEC = 3 * 3600


def get_today_str():
    return time.strftime("%Y-%m-%d", time.gmtime(time.time() + MSK_OFFSET_SEC))


def format_date_from_ts(ts):
    return time.strftime("%d.%m.%Y", time.gmtime(float(ts) + MSK_OFFSET_SEC))


def format_datetime_from_ts(ts):
    return time.strftime("%d.%m.%Y %H:%M", time.gmtime(float(ts) + MSK_OFFSET_SEC))


def format_time_left(expires_at):
    if not expires_at:
        return "бессрочно"
    rem = int(expires_at - time.time())
    if rem <= 0:
        return "истёк"
    days, rem = divmod(rem, 86400)
    hours, rem = divmod(rem, 3600)
    mins = max(1, rem // 60)
    if days > 0:
        return f"{days}д {hours}ч"
    if hours > 0:
        return f"{hours}ч {mins}м"
    return f"{mins}м"


def format_duration_human(seconds):
    sec = max(60, int(seconds))
    days, rem = divmod(sec, 86400)
    hours, rem = divmod(rem, 3600)
    mins = rem // 60
    parts = []
    if days > 0:
        parts.append(f"{days} дн.")
    if hours > 0:
        parts.append(f"{hours} ч.")
    if mins > 0 and days == 0:
        parts.append(f"{mins} мин.")
    return " ".join(parts) if parts else "1 мин."


def parse_chat_id_for_api(chat_id_str):
    s = str(chat_id_str or "").strip()
    if s.startswith("-") and s[1:].isdigit():
        return int(s)
    if s.isdigit():
        return int(s)
    return s


def normalize_tg_url(raw_url):
    u = (raw_url or "").strip()
    if not u:
        return ""
    low = u.lower()
    if low.startswith(("www.t.me/", "www.telegram.me/")):
        return "https://" + u[4:]
    if low.startswith(("t.me/", "telegram.me/")):
        return "https://" + u
    if u.startswith("@") and len(u) > 1:
        return "https://t.me/" + u.lstrip("@")
    return u


def is_valid_button_url(url):
    u = (url or "").strip().lower()
    return u.startswith(("https://", "http://", "tg://"))


def normalize_sponsor_chat_id(raw):
    s = (raw or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low.startswith(("https://t.me/", "http://t.me/", "t.me/", "https://telegram.me/", "http://telegram.me/", "telegram.me/")):
        if "?" in s:
            return ""
        slug = re.split(r"(?:t|telegram)\.me/", s, maxsplit=1, flags=re.IGNORECASE)[1].strip("/")
        if "/" in slug:
            return ""
        if slug and not slug.startswith("+") and not slug.lower().startswith("joinchat"):
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{3,31}", slug):
                return f"@{slug}"
        return ""
    if s.startswith("@"):
        if re.fullmatch(r"@[A-Za-z][A-Za-z0-9_]{3,31}", s):
            return s
        return ""
    if s.startswith("-") and s[1:].isdigit() and len(s) >= 6:
        return s
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{3,31}", s):
        return f"@{s}"
    return ""


def _is_main_channel_configured():
    if not CHANNEL_ID:
        return False
    valid_id = (
        CHANNEL_ID.startswith("@")
        or (CHANNEL_ID.startswith("-") and CHANNEL_ID[1:].isdigit() and len(CHANNEL_ID) >= 6)
    )
    return bool(valid_id and (CHANNEL_URL or CHANNEL_ID.startswith("@")))


def get_channel_chat_id():
    return parse_chat_id_for_api(CHANNEL_ID)


def get_channel_url():
    if CHANNEL_URL:
        return normalize_tg_url(CHANNEL_URL)
    if CHANNEL_ID.startswith("@"):
        return f"https://t.me/{CHANNEL_ID.lstrip('@')}"
    return ""


def get_required_bonus_channels():
    channels = []
    seen = set()
    if _is_main_channel_configured():
        cid_low = CHANNEL_ID.lower()
        seen.add(cid_low)
        channels.append(
            {
                "id": 0,
                "chat_id": CHANNEL_ID,
                "api_chat_id": get_channel_chat_id(),
                "url": get_channel_url(),
                "title": "Основной канал",
                "is_main": True,
                "link_only": False,
            }
        )
    with _sponsors_lock:
        active_sp = list(_sponsors)
    for sp in active_sp:
        cid_low = sp["chat_id"].lower()
        if cid_low in seen:
            continue
        seen.add(cid_low)
        is_link_only = sp["chat_id"].startswith("link:")
        channels.append(
            {
                "id": sp["id"],
                "chat_id": sp["chat_id"],
                "api_chat_id": None if is_link_only else parse_chat_id_for_api(sp["chat_id"]),
                "url": normalize_tg_url(sp["url"]),
                "title": sp["title"],
                "is_main": False,
                "link_only": is_link_only,
            }
        )
    return channels


def get_link_sponsors_signature():
    channels = get_required_bonus_channels()
    link_ids = sorted(str(ch["id"]) for ch in channels if ch.get("link_only"))
    return ",".join(link_ids)


def is_channel_bonus_enabled():
    return bool(get_required_bonus_channels())


def log_error(err_msg):
    print(f"[LOG] {err_msg}")


def is_admin(user_id):
    return user_id in ADMIN_IDS


def is_moderator(user_id):
    with _mods_lock:
        return user_id in _moderators


def is_staff(user_id):
    return is_admin(user_id) or is_moderator(user_id)


def check_rate_limit(user_id, action, min_interval=1.5, max_per_min=18):
    global _rate_last_prune
    if is_staff(user_id):
        return True
    now = time.time()
    key = (user_id, action)
    with _rate_lock:
        if now - _rate_last_prune > 300:
            cutoff = now - 60.0
            stale = [k for k, ts_list in _rate_buckets.items() if not ts_list or ts_list[-1] < cutoff]
            for k in stale:
                del _rate_buckets[k]
            _rate_last_prune = now

        history = [t for t in _rate_buckets.get(key, []) if now - t < 60.0]
        if history and (now - history[-1]) < min_interval:
            _rate_buckets[key] = history
            return False
        if len(history) >= max_per_min:
            _rate_buckets[key] = history
            return False
        history.append(now)
        _rate_buckets[key] = history
        return True


def get_bot_username():
    global _bot_username
    with _bot_username_lock:
        if _bot_username:
            return _bot_username
        try:
            me = bot.get_me()
            _bot_username = me.username
        except Exception as e:
            log_error(f"Не удалось получить username бота: {e}")
        return _bot_username


def get_support_url():
    contact = ADMIN_CONTACT.strip()
    if contact:
        low_c = contact.lower()
        if low_c.startswith(("http://", "https://", "tg://")):
            return contact
        if low_c.startswith(("t.me/", "telegram.me/")):
            return f"https://{contact}"
        return f"https://t.me/{contact.lstrip('@')}"

    if not ADMIN_IDS:
        return None

    admin_id = ADMIN_IDS[0]
    global _admin_username_cache
    with _admin_username_lock:
        if _admin_username_cache is None:
            try:
                chat = bot.get_chat(admin_id)
                _admin_username_cache = chat.username or ""
            except Exception as e:
                log_error(f"Не удалось получить username админа {admin_id}: {e}")
                return f"tg://user?id={admin_id}"
        uname = _admin_username_cache

    if uname:
        return f"https://t.me/{uname}"
    return f"tg://user?id={admin_id}"


def acquire_user(user_id):
    with _busy_lock:
        if user_id in _busy_users:
            return False
        _busy_users.add(user_id)
        return True


def release_user(user_id):
    with _busy_lock:
        _busy_users.discard(user_id)


def set_awaiting_profile(user_id, gender="m"):
    with _profile_lock:
        _awaiting_profile[user_id] = {
            "ts": time.time(),
            "gender": normalize_gender(gender),
        }


def pop_awaiting_profile(user_id):
    with _profile_lock:
        item = _awaiting_profile.pop(user_id, None)
    if not item:
        return False, False, "m"
    if (time.time() - item["ts"]) > PROFILE_WAIT_TTL:
        return False, True, item.get("gender", "m")
    return True, False, item.get("gender", "m")


def clear_awaiting_profile(user_id):
    with _profile_lock:
        return _awaiting_profile.pop(user_id, None) is not None


def is_awaiting_profile(user_id):
    with _profile_lock:
        item = _awaiting_profile.get(user_id)
    return bool(item and (time.time() - item["ts"] <= PROFILE_WAIT_TTL))


def set_awaiting_battle(user_id, gender="m", msg1=None):
    with _battle_lock:
        _awaiting_battle[user_id] = {
            "ts": time.time(),
            "gender": normalize_gender(gender),
            "msg1": msg1,
        }


def get_awaiting_battle(user_id):
    with _battle_lock:
        item = _awaiting_battle.get(user_id)
        if not item:
            return None, False
        if (time.time() - item["ts"]) > BATTLE_WAIT_TTL:
            _awaiting_battle.pop(user_id, None)
            return None, True
        return dict(item), False


def pop_awaiting_battle(user_id):
    with _battle_lock:
        item = _awaiting_battle.pop(user_id, None)
    if not item:
        return None, False
    if (time.time() - item["ts"]) > BATTLE_WAIT_TTL:
        return None, True
    return item, False


def clear_awaiting_battle(user_id):
    with _battle_lock:
        return _awaiting_battle.pop(user_id, None) is not None


def is_awaiting_battle(user_id):
    item, _ = get_awaiting_battle(user_id)
    return item is not None


def clear_broadcast_state(user_id):
    with _broadcast_lock:
        _broadcast_state.pop(user_id, None)


def set_awaiting_model(user_id):
    with _awaiting_model_lock:
        _awaiting_model.add(user_id)


def clear_awaiting_model(user_id):
    with _awaiting_model_lock:
        _awaiting_model.discard(user_id)


def is_awaiting_model(user_id):
    with _awaiting_model_lock:
        return user_id in _awaiting_model


def is_awaiting_broadcast(user_id):
    with _broadcast_lock:
        return _broadcast_state.get(user_id, {}).get("step") == "await_content"


def set_awaiting_promo(user_id):
    with _promo_wait_lock:
        _awaiting_promo[user_id] = time.time()


def clear_awaiting_promo(user_id):
    with _promo_wait_lock:
        return _awaiting_promo.pop(user_id, None) is not None


def is_awaiting_promo(user_id):
    with _promo_wait_lock:
        ts = _awaiting_promo.get(user_id)
    return bool(ts is not None and (time.time() - ts <= PROMO_WAIT_TTL))


def set_awaiting_restore(user_id):
    with _restore_lock:
        _awaiting_restore[user_id] = time.time()


def clear_awaiting_restore(user_id):
    with _restore_lock:
        return _awaiting_restore.pop(user_id, None) is not None


def is_awaiting_restore(user_id):
    with _restore_lock:
        ts = _awaiting_restore.get(user_id)
    return bool(ts is not None and (time.time() - ts <= RESTORE_WAIT_TTL))


def set_awaiting_sponsor(user_id, state_dict):
    payload = dict(state_dict or {})
    payload["ts"] = time.time()
    with _sponsor_wait_lock:
        _awaiting_sponsor[user_id] = payload


def get_awaiting_sponsor(user_id):
    with _sponsor_wait_lock:
        item = _awaiting_sponsor.get(user_id)
        if not item:
            return None
        if (time.time() - item.get("ts", 0)) > SPONSOR_WAIT_TTL:
            _awaiting_sponsor.pop(user_id, None)
            return None
        return dict(item)


def clear_awaiting_sponsor(user_id):
    with _sponsor_wait_lock:
        return _awaiting_sponsor.pop(user_id, None) is not None


def is_awaiting_sponsor(user_id):
    return get_awaiting_sponsor(user_id) is not None


def clear_pending_modes(user_id):
    clear_awaiting_profile(user_id)
    clear_awaiting_battle(user_id)
    clear_broadcast_state(user_id)
    clear_awaiting_model(user_id)
    clear_awaiting_promo(user_id)
    clear_awaiting_restore(user_id)
    clear_awaiting_sponsor(user_id)


def get_db():
    return sqlite3.connect(DB_PATH, timeout=20)


@contextmanager
def db_conn():
    conn = get_db()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")

        cursor.execute(
            f"""
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY,
                username TEXT DEFAULT '',
                first_name TEXT DEFAULT '',
                free_limit INTEGER DEFAULT {DEFAULT_FREE_LIMIT},
                is_premium INTEGER DEFAULT 0,
                pro_tier INTEGER DEFAULT 0,
                pro_until INTEGER DEFAULT 0,
                pro_source TEXT DEFAULT '',
                pro_daily_limit INTEGER DEFAULT 0,
                pro_reminded_until INTEGER DEFAULT 0,
                is_adult INTEGER DEFAULT 0,
                is_banned INTEGER DEFAULT 0,
                referred_by INTEGER DEFAULT NULL,
                referrals_count INTEGER DEFAULT 0,
                ref_credited INTEGER DEFAULT 0,
                daily_used INTEGER DEFAULT 0,
                daily_reset_date TEXT DEFAULT '',
                scans_count INTEGER DEFAULT 0,
                best_score REAL DEFAULT 0.0,
                last_score REAL DEFAULT 0.0,
                prev_score REAL DEFAULT 0.0,
                active_promo TEXT DEFAULT '',
                ref_milestone_claimed INTEGER DEFAULT 0,
                channel_bonus_claimed INTEGER DEFAULT 0,
                op_reward_claimed_wave INTEGER DEFAULT 0,
                op_confirmed_sig TEXT DEFAULT '',
                gender TEXT DEFAULT 'm',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS photo_cache (
                photo_hash TEXT PRIMARY KEY,
                scores_text TEXT,
                full_text TEXT,
                card_image BLOB DEFAULT NULL,
                card_file_id TEXT DEFAULT '',
                growth_plan TEXT DEFAULT '',
                share_file_id TEXT DEFAULT '',
                metrics_json TEXT DEFAULT '',
                source_file_id TEXT DEFAULT '',
                last_used TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_photo_cache_last_used ON photo_cache(last_used DESC)"
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS payment_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                plan_id TEXT NOT NULL,
                promo_code TEXT DEFAULT '',
                rub_amount INTEGER DEFAULT 0,
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS crypto_payments (
                invoice_id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                plan_id TEXT NOT NULL,
                promo_code TEXT DEFAULT '',
                rub_amount INTEGER NOT NULL,
                status TEXT DEFAULT 'active',
                pay_url TEXT DEFAULT '',
                expires_at INTEGER DEFAULT 0,
                created_at INTEGER DEFAULT 0,
                paid_at INTEGER DEFAULT 0
            )
            """
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_crypto_payments_status ON crypto_payments(status, expires_at)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_crypto_payments_user ON crypto_payments(user_id, status)"
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS stars_payments (
                charge_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                plan_id TEXT NOT NULL,
                amount INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS bot_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS promocodes (
                code TEXT PRIMARY KEY,
                promo_type TEXT NOT NULL,
                value INTEGER NOT NULL,
                max_uses INTEGER DEFAULT 0,
                used_count INTEGER DEFAULT 0,
                expires_at INTEGER DEFAULT 0,
                is_active INTEGER DEFAULT 1,
                extra_data TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS promo_uses (
                code TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                used_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (code, user_id)
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS plans (
                plan_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                desc TEXT DEFAULT '',
                stars INTEGER NOT NULL,
                rub INTEGER NOT NULL,
                plan_type TEXT NOT NULL,
                amount INTEGER DEFAULT 0,
                daily_limit INTEGER DEFAULT 0,
                sort_order INTEGER DEFAULT 100,
                is_active INTEGER DEFAULT 1
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS moderators (
                user_id INTEGER PRIMARY KEY,
                added_by INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS sponsors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL UNIQUE,
                url TEXT NOT NULL,
                title TEXT NOT NULL,
                is_active INTEGER DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS daily_stats (
                day TEXT PRIMARY KEY,
                scans INTEGER DEFAULT 0
            )
            """
        )


def create_db_backup_file():
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(time.time() + MSK_OFFSET_SEC))
    out_path = os.path.join(tempfile.gettempdir(), f"adonis_backup_{stamp}.db")
    with _db_maintenance_lock:
        src = sqlite3.connect(DB_PATH, timeout=30)
        dst = sqlite3.connect(out_path, timeout=30)
        try:
            src.backup(dst)
            users_cnt = dst.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        finally:
            dst.close()
            src.close()
    size_bytes = os.path.getsize(out_path) if os.path.isfile(out_path) else 0
    return out_path, int(users_cnt), int(size_bytes)


def restore_db_from_file(src_path):
    if not src_path or not os.path.isfile(src_path):
        return False, 0, 0, "Файл не найден."
    if os.path.getsize(src_path) < 100:
        return False, 0, 0, "Файл пустой или повреждён."

    with open(src_path, "rb") as f:
        header = f.read(16)
    if header != b"SQLite format 3\x00":
        return False, 0, 0, "Это не SQLite-база данных (.db)."

    try:
        chk = sqlite3.connect(src_path, timeout=20)
        try:
            integrity = chk.execute("PRAGMA integrity_check").fetchone()
            if not integrity or str(integrity[0]).lower() != "ok":
                return False, 0, 0, f"База повреждена: {integrity}"
            tbl = chk.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='users'"
            ).fetchone()
            if not tbl:
                return False, 0, 0, "В этой базе отсутствует таблица users."
        finally:
            chk.close()
    except Exception as err:
        return False, 0, 0, f"Не удалось проверить базу: {err}"

    safety_path = os.path.join(tempfile.gettempdir(), f"adonis_pre_restore_{int(time.time())}.db")
    with _db_maintenance_lock:
        try:
            cur_conn = sqlite3.connect(DB_PATH, timeout=30)
            sav_conn = sqlite3.connect(safety_path, timeout=30)
            try:
                cur_conn.backup(sav_conn)
            finally:
                sav_conn.close()
                cur_conn.close()
        except Exception as e:
            log_error(f"Pre-restore backup skipped: {e}")

        src_conn = sqlite3.connect(src_path, timeout=30)
        dst_conn = sqlite3.connect(DB_PATH, timeout=30)
        try:
            src_conn.backup(dst_conn)
        except Exception as err:
            return False, 0, 0, f"Ошибка записи базы: {err}"
        finally:
            dst_conn.close()
            src_conn.close()

    init_db()
    ensure_user_columns()
    load_active_models_from_db()
    load_plans_from_db()
    load_moderators_from_db()
    load_sponsors_from_db()
    load_op_reward_from_db()

    with db_conn() as conn:
        c = conn.cursor()
        users_cnt = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        scans_sum = c.execute("SELECT COALESCE(SUM(scans_count), 0) FROM users").fetchone()[0]

    return True, int(users_cnt), int(scans_sum), ""


def load_active_models_from_db():
    global _active_models
    try:
        with db_conn() as conn:
            c = conn.cursor()
            c.execute("SELECT value FROM bot_settings WHERE key = 'gemini_models'")
            row = c.fetchone()
        if row and row[0].strip():
            parsed = [m.strip() for m in row[0].split(",") if m.strip()]
            if parsed:
                with _models_lock:
                    _active_models = parsed
                print(f"[Models] Загружены из БД: {', '.join(parsed)}")
                return
    except Exception as e:
        log_error(f"Не удалось загрузить модели из БД: {e}")

    with _models_lock:
        print(f"[Models] Активные модели: {', '.join(_active_models)}")


def get_active_models():
    with _models_lock:
        return list(_active_models)


def parse_models_input(raw_text):
    tokens = [t.strip() for t in re.split(r"[,;\s]+", (raw_text or "").strip()) if t.strip()]
    valid = []
    for tok in tokens:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._\-]{1,63}", tok) and tok not in valid:
            valid.append(tok)
    return valid


def reset_model_cooldowns():
    with _key_lock:
        _model_blocked_until.clear()
        _pair_blocked_until.clear()


def set_active_models(models_list):
    global _active_models
    cleaned = [m.strip() for m in models_list if m.strip()]
    if not cleaned:
        cleaned = list(DEFAULT_MODELS)

    with db_conn() as conn:
        conn.cursor().execute(
            "INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('gemini_models', ?)",
            (",".join(cleaned),),
        )

    with _models_lock:
        _active_models = list(cleaned)

    reset_model_cooldowns()
    return cleaned


def seed_default_plans_if_empty():
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM plans")
        if c.fetchone()[0] > 0:
            return
        for pid, p in DEFAULT_PLANS.items():
            c.execute(
                """
                INSERT OR IGNORE INTO plans (
                    plan_id, title, desc, stars, rub, plan_type,
                    amount, daily_limit, sort_order, is_active
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    p["title"],
                    p["desc"],
                    int(p["stars"]),
                    int(p["rub"]),
                    p["type"],
                    int(p["amount"]),
                    int(p.get("daily_limit", 0)),
                    int(p.get("sort_order", 100)),
                    int(p.get("is_active", 1)),
                ),
            )


def load_plans_from_db():
    seed_default_plans_if_empty()
    loaded = {}
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT plan_id, title, COALESCE(desc, ''), stars, rub, plan_type,
                   COALESCE(amount, 0), COALESCE(daily_limit, 0),
                   COALESCE(sort_order, 100), COALESCE(is_active, 1)
            FROM plans
            WHERE COALESCE(is_active, 1) = 1
            ORDER BY sort_order ASC, plan_id ASC
            """
        )
        for row in c.fetchall():
            loaded[row[0]] = {
                "title": row[1],
                "desc": row[2],
                "stars": int(row[3]),
                "rub": int(row[4]),
                "type": row[5],
                "amount": int(row[6]),
                "daily_limit": int(row[7]),
                "sort_order": int(row[8]),
                "is_active": int(row[9]),
            }
    with _plans_lock:
        PLANS.clear()
        PLANS.update(loaded)
    return dict(loaded)


def get_all_plans_db():
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT plan_id, title, COALESCE(desc, ''), stars, rub, plan_type,
                   COALESCE(amount, 0), COALESCE(daily_limit, 0),
                   COALESCE(sort_order, 100), COALESCE(is_active, 1)
            FROM plans
            ORDER BY sort_order ASC, plan_id ASC
            """
        )
        rows = c.fetchall()
    result = {}
    for row in rows:
        result[row[0]] = {
            "title": row[1],
            "desc": row[2],
            "stars": int(row[3]),
            "rub": int(row[4]),
            "type": row[5],
            "amount": int(row[6]),
            "daily_limit": int(row[7]),
            "sort_order": int(row[8]),
            "is_active": int(row[9]),
        }
    return result


def get_plan_any(plan_id):
    pid = (plan_id or "").strip().lower()
    if not pid:
        return None
    with _plans_lock:
        if pid in PLANS:
            return dict(PLANS[pid])
    all_p = get_all_plans_db()
    if pid in all_p:
        return all_p[pid]
    return DEFAULT_PLANS.get(pid)


def upsert_plan_db(
    plan_id,
    title,
    stars,
    rub,
    plan_type,
    amount=0,
    daily_limit=0,
    desc="",
    sort_order=None,
    is_active=1,
):
    pid = re.sub(r"[^a-z0-9_]", "", (plan_id or "").strip().lower())[:24]
    if not pid:
        raise ValueError("Некорректный ID тарифа (используй латиницу/цифры/_).")
    stars = max(1, int(stars))
    rub = max(1, int(rub))
    amount = max(0, int(amount))
    daily_limit = max(0, int(daily_limit))

    with db_conn() as conn:
        c = conn.cursor()
        if sort_order is None:
            c.execute("SELECT sort_order FROM plans WHERE plan_id = ?", (pid,))
            ex = c.fetchone()
            if ex:
                sort_order = int(ex[0])
            else:
                c.execute("SELECT COALESCE(MAX(sort_order), 60) + 10 FROM plans")
                sort_order = int(c.fetchone()[0])

        if not desc:
            if plan_type == "pack":
                desc = f"Пакет из {amount} сканов внешности (не сгорают)"
            elif plan_type == "pro_life":
                dl = daily_limit or PRO_LIFE_DAILY_LIMIT
                desc = f"До {dl} сканов/день, анализ профиля, топ-приоритет и все функции навсегда"
            elif plan_type == "pro_hours":
                dl = daily_limit or PRO30_DAILY_LIMIT
                desc = f"До {dl} сканов/день, анализ профиля, план роста и приоритет на {amount} ч."
            else:
                dl = daily_limit or (PRO7_DAILY_LIMIT if plan_type == "pro7" else PRO30_DAILY_LIMIT)
                desc = f"До {dl} сканов/день, анализ профиля, план роста и приоритет на {amount} дн."

        c.execute(
            """
            INSERT OR REPLACE INTO plans (
                plan_id, title, desc, stars, rub, plan_type,
                amount, daily_limit, sort_order, is_active
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                title.strip()[:64],
                desc.strip()[:240],
                stars,
                rub,
                plan_type,
                amount,
                daily_limit,
                int(sort_order),
                int(is_active),
            ),
        )
    load_plans_from_db()
    return pid


def update_plan_prices_db(plan_id, stars=None, rub=None, title=None, daily_limit=None, desc=None):
    pid = (plan_id or "").strip().lower()
    all_p = get_all_plans_db()
    if pid not in all_p:
        return False
    cur = all_p[pid]
    new_stars = max(1, int(stars)) if stars is not None else cur["stars"]
    new_rub = max(1, int(rub)) if rub is not None else cur["rub"]
    new_title = title.strip()[:64] if title else cur["title"]
    new_dl = max(0, int(daily_limit)) if daily_limit is not None else cur["daily_limit"]
    new_desc = desc.strip()[:240] if desc else cur["desc"]
    with db_conn() as conn:
        conn.cursor().execute(
            """
            UPDATE plans
            SET stars = ?, rub = ?, title = ?, daily_limit = ?, desc = ?
            WHERE plan_id = ?
            """,
            (new_stars, new_rub, new_title, new_dl, new_desc, pid),
        )
    load_plans_from_db()
    return True


def delete_plan_db(plan_id):
    pid = (plan_id or "").strip().lower()
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("DELETE FROM plans WHERE plan_id = ?", (pid,))
        deleted = c.rowcount > 0
    if deleted:
        load_plans_from_db()
    return deleted


def toggle_plan_active_db(plan_id, is_active):
    pid = (plan_id or "").strip().lower()
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("UPDATE plans SET is_active = ? WHERE plan_id = ?", (1 if is_active else 0, pid))
        updated = c.rowcount > 0
    if updated:
        load_plans_from_db()
    return updated


def reset_plans_to_default_db():
    with db_conn() as conn:
        conn.cursor().execute("DELETE FROM plans")
    return load_plans_from_db()


def load_moderators_from_db():
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT user_id FROM moderators")
        ids = {int(row[0]) for row in c.fetchall()}
    with _mods_lock:
        _moderators.clear()
        _moderators.update(ids)
    return set(ids)


def add_moderator_db(target_id, added_by=0):
    uid = int(target_id)
    ensure_user(uid)
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            "INSERT OR IGNORE INTO moderators (user_id, added_by) VALUES (?, ?)",
            (uid, int(added_by)),
        )
        added = c.rowcount > 0
    with _mods_lock:
        _moderators.add(uid)
    return added


def remove_moderator_db(target_id):
    uid = int(target_id)
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("DELETE FROM moderators WHERE user_id = ?", (uid,))
        removed = c.rowcount > 0
    with _mods_lock:
        _moderators.discard(uid)
    return removed


def list_moderators_db():
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT m.user_id, COALESCE(u.username, ''), COALESCE(u.first_name, ''), m.created_at
            FROM moderators m
            LEFT JOIN users u ON u.user_id = m.user_id
            ORDER BY m.created_at ASC
            """
        )
        return c.fetchall()


def load_sponsors_from_db():
    loaded = []
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT id, chat_id, url, title, COALESCE(is_active, 1)
            FROM sponsors
            WHERE COALESCE(is_active, 1) = 1
            ORDER BY id ASC
            """
        )
        for row in c.fetchall():
            loaded.append(
                {
                    "id": int(row[0]),
                    "chat_id": row[1],
                    "url": normalize_tg_url(row[2]),
                    "title": row[3],
                    "is_active": int(row[4]),
                }
            )
    with _sponsors_lock:
        _sponsors.clear()
        _sponsors.extend(loaded)
    return list(loaded)


def get_all_sponsors_db():
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT id, chat_id, url, title, COALESCE(is_active, 1)
            FROM sponsors
            ORDER BY id ASC
            """
        )
        rows = c.fetchall()
    return [
        {
            "id": int(row[0]),
            "chat_id": row[1],
            "url": normalize_tg_url(row[2]),
            "title": row[3],
            "is_active": int(row[4]),
            "link_only": str(row[1] or "").startswith("link:"),
        }
        for row in rows
    ]


def add_sponsor_db(chat_id, url, title):
    clean_url = normalize_tg_url(url)
    cid = normalize_sponsor_chat_id(chat_id) if chat_id else ""

    if not cid:
        raw_cid = normalize_tg_url(str(chat_id or "").strip())
        if not clean_url and raw_cid.lower().startswith(("https://", "http://")):
            clean_url = raw_cid
        if not clean_url.lower().startswith(("https://", "http://")):
            raise ValueError("Укажи @channel, ID (-100...) или корректную ссылку https://t.me/...")
        cid = "link:" + hashlib.md5(clean_url.encode("utf-8")).hexdigest()[:10]
    else:
        if not clean_url and cid.startswith("@"):
            clean_url = f"https://t.me/{cid.lstrip('@')}"
        if not clean_url.lower().startswith(("https://", "http://")):
            raise ValueError("Для приватного канала укажи ссылку https://t.me/...")

    default_title = "Канал спонсора" if cid.startswith("link:") else cid
    clean_title = (title or "").strip()[:64] or default_title
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT id FROM sponsors WHERE LOWER(chat_id) = LOWER(?)", (cid,))
        ex = c.fetchone()
        if ex:
            sid = int(ex[0])
            c.execute(
                "UPDATE sponsors SET chat_id = ?, url = ?, title = ?, is_active = 1 WHERE id = ?",
                (cid, clean_url, clean_title, sid),
            )
        else:
            c.execute(
                "INSERT INTO sponsors (chat_id, url, title, is_active) VALUES (?, ?, ?, 1)",
                (cid, clean_url, clean_title),
            )
            sid = int(c.lastrowid)
    load_sponsors_from_db()
    return sid


def delete_sponsor_db(identifier):
    raw = str(identifier or "").strip().lstrip("№" + chr(35))
    if not raw:
        return False
    raw_url = normalize_tg_url(raw)
    with db_conn() as conn:
        c = conn.cursor()
        if raw.isdigit() and len(raw) <= 6:
            c.execute("DELETE FROM sponsors WHERE id = ?", (int(raw),))
        else:
            norm = normalize_sponsor_chat_id(raw) or raw
            c.execute(
                "DELETE FROM sponsors WHERE LOWER(chat_id) = LOWER(?) OR LOWER(url) = LOWER(?) OR LOWER(url) = LOWER(?)",
                (norm, raw, raw_url),
            )
        deleted = c.rowcount > 0
    if deleted:
        load_sponsors_from_db()
    return deleted


def toggle_sponsor_active_db(identifier, is_active):
    raw = str(identifier or "").strip().lstrip("№" + chr(35))
    if not raw:
        return False
    raw_url = normalize_tg_url(raw)
    val = 1 if is_active else 0
    with db_conn() as conn:
        c = conn.cursor()
        if raw.isdigit() and len(raw) <= 6:
            c.execute("UPDATE sponsors SET is_active = ? WHERE id = ?", (val, int(raw)))
        else:
            norm = normalize_sponsor_chat_id(raw) or raw
            c.execute(
                "UPDATE sponsors SET is_active = ? WHERE LOWER(chat_id) = LOWER(?) OR LOWER(url) = LOWER(?) OR LOWER(url) = LOWER(?)",
                (val, norm, raw, raw_url),
            )
        updated = c.rowcount > 0
    if updated:
        load_sponsors_from_db()
    return updated


def pluralize_ru(n, form1, form2, form5):
    num = abs(int(n)) % 100
    rem = num % 10
    if 11 <= num <= 19:
        return form5
    if rem == 1:
        return form1
    if 2 <= rem <= 4:
        return form2
    return form5


def load_op_reward_from_db():
    rtype = "scans"
    rval = CHANNEL_SUB_BONUS
    wave = 1
    try:
        with db_conn() as conn:
            c = conn.cursor()
            rows = dict(
                c.execute(
                    "SELECT key, value FROM bot_settings WHERE key IN ('op_reward_type', 'op_reward_value', 'op_reward_wave')"
                ).fetchall()
            )
        if rows.get("op_reward_type") in ("scans", "pro_sec", "none"):
            rtype = rows["op_reward_type"]
        if str(rows.get("op_reward_value", "")).isdigit():
            rval = int(rows["op_reward_value"])
        if str(rows.get("op_reward_wave", "")).isdigit():
            wave = max(1, int(rows["op_reward_wave"]))
        if rtype == "scans" and rval <= 0:
            rtype = "none"
            rval = 0
        elif rtype == "pro_sec" and rval < 60:
            rtype = "none"
            rval = 0
    except Exception as e:
        log_error(f"load_op_reward_from_db: {e}")

    with _op_reward_lock:
        _op_reward["type"] = rtype
        _op_reward["value"] = rval
        _op_reward["wave"] = wave
    return dict(_op_reward)


def get_op_reward_config():
    with _op_reward_lock:
        return dict(_op_reward)


def set_op_reward_config(reward_type, value, bump_wave=False):
    rtype = reward_type if reward_type in ("scans", "pro_sec", "none") else "none"
    rval = max(0, int(value))
    if rtype == "scans" and rval <= 0:
        rtype, rval = "none", 0
    elif rtype == "pro_sec" and rval < 60:
        rtype, rval = "none", 0

    with _op_reward_lock:
        new_wave = int(_op_reward["wave"]) + (1 if bump_wave else 0)

    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            "INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('op_reward_type', ?)",
            (rtype,),
        )
        c.execute(
            "INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('op_reward_value', ?)",
            (str(rval),),
        )
        c.execute(
            "INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('op_reward_wave', ?)",
            (str(new_wave),),
        )

    with _op_reward_lock:
        _op_reward["type"] = rtype
        _op_reward["value"] = rval
        _op_reward["wave"] = new_wave
        return dict(_op_reward)


def bump_op_reward_wave():
    cfg = get_op_reward_config()
    return set_op_reward_config(cfg["type"], cfg["value"], bump_wave=True)


def parse_op_reward_token(tok, allow_plain_int=True):
    s = (tok or "").strip().lower()
    if not s:
        return None, 0

    if s in ("выкл", "off", "нет", "no", "none", "0", "+0", "безнаграды", "без_награды", "безбонуса", "без_бонуса"):
        return "none", 0

    if allow_plain_int and re.fullmatch(r"\d{1,3}", s):
        val = int(s)
        if val == 0:
            return "none", 0
        if 1 <= val <= 500:
            return "scans", val
        return None, 0

    m_plus = re.fullmatch(r"\+(\d{1,3})", s)
    if m_plus:
        val = int(m_plus.group(1))
        if val == 0:
            return "none", 0
        if 1 <= val <= 500:
            return "scans", val
        return None, 0

    m_scans = re.fullmatch(r"\+?(\d{1,3})(?:скан(?:а|ов)?|рейт(?:а|ов)?|scans?|rates?|s)", s)
    if m_scans:
        val = int(m_scans.group(1))
        if val == 0:
            return "none", 0
        if 1 <= val <= 500:
            return "scans", val
        return None, 0

    m_pro = re.fullmatch(
        r"\+?(?:(?:pro|про|прем)[:_\-]?)?(\d{1,4})(м|мин|m|min|ч|час|часа|часов|h|hr|д|дн|дня|дней|d|day|days|н|нед|w)",
        s,
    )
    if m_pro:
        val = int(m_pro.group(1))
        unit = m_pro.group(2)
        if val <= 0:
            return None, 0
        if unit in ("м", "мин", "m", "min"):
            secs = val * 60
        elif unit in ("ч", "час", "часа", "часов", "h", "hr"):
            secs = val * 3600
        elif unit in ("н", "нед", "w"):
            secs = val * 7 * 86400
        else:
            secs = val * 86400
        return "pro_sec", min(secs, 365 * 86400)

    return None, 0


def format_op_reward_label(cfg=None, short=False):
    c = cfg if cfg is not None else get_op_reward_config()
    rtype = c.get("type", "none")
    rval = int(c.get("value", 0))
    if rtype == "scans" and rval > 0:
        word = pluralize_ru(rval, "бесплатный рейт", "бесплатных рейта", "бесплатных рейтов")
        return f"+{rval} {word}"
    if rtype == "pro_sec" and rval >= 60:
        return f"PRO на {format_duration_human(rval)}"
    return "отключена"


def ensure_user_columns():
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(users)")
        existing = {row[1] for row in cursor.fetchall()}
        adding_ref_credited = "ref_credited" not in existing
        adding_op_wave = "op_reward_claimed_wave" not in existing

        migrations = [
            ("username", "TEXT DEFAULT ''"),
            ("first_name", "TEXT DEFAULT ''"),
            ("is_adult", "INTEGER DEFAULT 0"),
            ("is_banned", "INTEGER DEFAULT 0"),
            ("referred_by", "INTEGER DEFAULT NULL"),
            ("referrals_count", "INTEGER DEFAULT 0"),
            ("ref_credited", "INTEGER DEFAULT 0"),
            ("daily_used", "INTEGER DEFAULT 0"),
            ("daily_reset_date", "TEXT DEFAULT ''"),
            ("pro_tier", "INTEGER DEFAULT 0"),
            ("pro_until", "INTEGER DEFAULT 0"),
            ("pro_source", "TEXT DEFAULT ''"),
            ("pro_daily_limit", "INTEGER DEFAULT 0"),
            ("pro_reminded_until", "INTEGER DEFAULT 0"),
            ("scans_count", "INTEGER DEFAULT 0"),
            ("best_score", "REAL DEFAULT 0.0"),
            ("last_score", "REAL DEFAULT 0.0"),
            ("prev_score", "REAL DEFAULT 0.0"),
            ("active_promo", "TEXT DEFAULT ''"),
            ("ref_milestone_claimed", "INTEGER DEFAULT 0"),
            ("channel_bonus_claimed", "INTEGER DEFAULT 0"),
            ("op_reward_claimed_wave", "INTEGER DEFAULT 0"),
            ("op_confirmed_sig", "TEXT DEFAULT ''"),
            ("gender", "TEXT DEFAULT 'm'"),
        ]
        for col, col_def in migrations:
            if col not in existing:
                cursor.execute(f"ALTER TABLE users ADD COLUMN {col} {col_def}")

        if adding_ref_credited:
            cursor.execute(
                "UPDATE users SET ref_credited = 1 WHERE referred_by IS NOT NULL"
            )

        if adding_op_wave:
            cursor.execute(
                "UPDATE users SET op_reward_claimed_wave = 1 WHERE COALESCE(channel_bonus_claimed, 0) = 1"
            )

        cursor.execute(
            """
            UPDATE users
            SET pro_tier = 2, pro_until = 0
            WHERE is_premium = 1 AND COALESCE(pro_tier, 0) = 0
            """
        )

        cursor.execute(
            """
            UPDATE users
            SET pro_source = (
                SELECT plan_id FROM stars_payments
                WHERE stars_payments.user_id = users.user_id
                  AND plan_id IN ('pro24h', 'pro7', 'pro14', 'pro30', 'pro180', 'pro_life')
                ORDER BY created_at DESC LIMIT 1
            )
            WHERE COALESCE(pro_tier, 0) > 0 AND COALESCE(pro_source, '') = ''
              AND EXISTS (
                  SELECT 1 FROM stars_payments
                  WHERE stars_payments.user_id = users.user_id
                    AND plan_id IN ('pro24h', 'pro7', 'pro14', 'pro30', 'pro180', 'pro_life')
              )
            """
        )
        cursor.execute(
            """
            UPDATE users
            SET pro_source = (
                SELECT plan_id FROM crypto_payments
                WHERE crypto_payments.user_id = users.user_id
                  AND status = 'paid'
                  AND plan_id IN ('pro24h', 'pro7', 'pro14', 'pro30', 'pro180', 'pro_life')
                ORDER BY paid_at DESC LIMIT 1
            )
            WHERE COALESCE(pro_tier, 0) > 0 AND COALESCE(pro_source, '') = ''
              AND EXISTS (
                  SELECT 1 FROM crypto_payments
                  WHERE crypto_payments.user_id = users.user_id
                    AND status = 'paid'
                    AND plan_id IN ('pro24h', 'pro7', 'pro14', 'pro30', 'pro180', 'pro_life')
              )
            """
        )
        cursor.execute(
            """
            UPDATE users
            SET pro_source = (
                SELECT plan_id FROM payment_requests
                WHERE payment_requests.user_id = users.user_id
                  AND status = 'approved'
                  AND plan_id IN ('pro24h', 'pro7', 'pro14', 'pro30', 'pro180', 'pro_life')
                ORDER BY id DESC LIMIT 1
            )
            WHERE COALESCE(pro_tier, 0) > 0 AND COALESCE(pro_source, '') = ''
              AND EXISTS (
                  SELECT 1 FROM payment_requests
                  WHERE payment_requests.user_id = users.user_id
                    AND status = 'approved'
                    AND plan_id IN ('pro24h', 'pro7', 'pro14', 'pro30', 'pro180', 'pro_life')
              )
            """
        )
        cursor.execute(
            """
            UPDATE users
            SET pro_source = 'ref'
            WHERE COALESCE(pro_tier, 0) IN (1, 3)
              AND COALESCE(pro_source, '') = ''
              AND COALESCE(ref_milestone_claimed, 0) > 0
            """
        )
        cursor.execute(
            """
            UPDATE users
            SET pro_source = 'promo'
            WHERE COALESCE(pro_tier, 0) IN (1, 3)
              AND COALESCE(pro_source, '') = ''
              AND EXISTS (
                  SELECT 1 FROM promo_uses pu
                  JOIN promocodes pc ON pc.code = pu.code
                  WHERE pu.user_id = users.user_id
                    AND pc.promo_type IN ('pro_days', 'pro_sec', 'pro_life', 'plan')
              )
            """
        )
        cursor.execute(
            """
            UPDATE users
            SET pro_source = 'admin'
            WHERE COALESCE(pro_tier, 0) > 0 AND COALESCE(pro_source, '') = ''
            """
        )

        cursor.execute("PRAGMA table_info(photo_cache)")
        cache_cols = {row[1] for row in cursor.fetchall()}
        cache_migrations = [
            ("card_image", "BLOB DEFAULT NULL"),
            ("card_file_id", "TEXT DEFAULT ''"),
            ("growth_plan", "TEXT DEFAULT ''"),
            ("share_file_id", "TEXT DEFAULT ''"),
            ("metrics_json", "TEXT DEFAULT ''"),
            ("source_file_id", "TEXT DEFAULT ''"),
        ]
        for col, col_def in cache_migrations:
            if col not in cache_cols:
                cursor.execute(f"ALTER TABLE photo_cache ADD COLUMN {col} {col_def}")

        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_photo_cache_last_used ON photo_cache(last_used DESC)"
        )

        cursor.execute("PRAGMA table_info(payment_requests)")
        pay_cols = {row[1] for row in cursor.fetchall()}
        if "promo_code" not in pay_cols:
            cursor.execute(
                "ALTER TABLE payment_requests ADD COLUMN promo_code TEXT DEFAULT ''"
            )
        if "rub_amount" not in pay_cols:
            cursor.execute(
                "ALTER TABLE payment_requests ADD COLUMN rub_amount INTEGER DEFAULT 0"
            )

        cursor.execute("PRAGMA table_info(promocodes)")
        promo_cols = {row[1] for row in cursor.fetchall()}
        if "extra_data" not in promo_cols:
            cursor.execute(
                "ALTER TABLE promocodes ADD COLUMN extra_data TEXT DEFAULT ''"
            )


def ensure_user(user_id, username="", first_name=""):
    uname = (username or "").lstrip("@").lower()
    fname = (first_name or "")[:64]
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR IGNORE INTO users (
                user_id, username, first_name, free_limit, is_premium,
                pro_tier, pro_until, is_adult, is_banned, referrals_count, ref_credited, gender
            )
            VALUES (?, ?, ?, ?, 0, 0, 0, 0, 0, 0, 0, 'm')
            """,
            (user_id, uname, fname, DEFAULT_FREE_LIMIT),
        )
        if uname or fname:
            cursor.execute(
                """
                UPDATE users
                SET username = CASE WHEN ? != '' THEN ? ELSE username END,
                    first_name = CASE WHEN ? != '' THEN ? ELSE first_name END
                WHERE user_id = ?
                """,
                (uname, uname, fname, fname, user_id),
            )


def touch_user(tg_user):
    if not tg_user:
        return
    ensure_user(
        tg_user.id,
        username=getattr(tg_user, "username", "") or "",
        first_name=getattr(tg_user, "first_name", "") or "",
    )


def get_user_gender(user_id):
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT COALESCE(gender, 'm') FROM users WHERE user_id = ?", (user_id,))
        row = c.fetchone()
    return normalize_gender(row[0] if row else "m")


def set_user_gender(user_id, gender):
    g = normalize_gender(gender)
    ensure_user(user_id)
    with db_conn() as conn:
        conn.cursor().execute(
            "UPDATE users SET gender = ? WHERE user_id = ?",
            (g, user_id),
        )
    return g


def get_user_op_confirmed_sig(user_id):
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT COALESCE(op_confirmed_sig, '') FROM users WHERE user_id = ?", (user_id,))
        row = c.fetchone()
    return (row[0] or "").strip() if row else ""


def set_user_op_confirmed_sig(user_id, sig):
    ensure_user(user_id)
    with db_conn() as conn:
        conn.cursor().execute(
            "UPDATE users SET op_confirmed_sig = ? WHERE user_id = ?",
            (str(sig or "").strip(), user_id),
        )


def get_user_op_confirmed_ids(user_id):
    raw = get_user_op_confirmed_sig(user_id)
    if not raw:
        return set()
    return {tok.strip() for tok in raw.split(",") if tok.strip()}


def add_user_op_confirmed_ids(user_id, new_ids):
    if not new_ids:
        return
    cur = get_user_op_confirmed_ids(user_id)
    for item in new_ids:
        s = str(item).strip()
        if s:
            cur.add(s)
    active_ids = {str(ch["id"]) for ch in get_required_bonus_channels()}
    if active_ids:
        cur = cur & active_ids
    set_user_op_confirmed_sig(user_id, ",".join(sorted(cur)))


PRO_SOURCE_LABELS = {
    "ref": "🤝 За друзей",
    "promo": "🎁 Промокод",
    "admin": "👑 Выдан админом",
    "op_reward": "📢 За подписку (ОП)",
    "pro24h": "💳 PRO на сутки",
    "pro7": "💳 PRO на неделю",
    "pro14": "💳 PRO 14 дней",
    "pro30": "💳 PRO на 30 дней",
    "pro180": "💳 PRO на 6 месяцев",
    "pro_life": "💳 PRO Навсегда",
}


def format_pro_source(source, pro_tier=0):
    src = (source or "").strip().lower()
    if src in PRO_SOURCE_LABELS:
        return PRO_SOURCE_LABELS[src]
    if src:
        plan = get_plan_any(src)
        if plan:
            return f"💳 {plan['title']}"
    if pro_tier == 2:
        return "💎 Навсегда"
    if pro_tier == 3:
        return "✨ Неделя"
    if pro_tier == 1:
        return "👑 PRO"
    return "—"


def get_user_pro_source(user_id):
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT COALESCE(pro_source, '') FROM users WHERE user_id = ?", (user_id,))
        row = c.fetchone()
    return (row[0] or "").strip().lower() if row else ""


def register_user_if_new(tg_user, referrer_id=None):
    user_id = tg_user.id
    uname = (getattr(tg_user, "username", "") or "").lstrip("@").lower()
    fname = (getattr(tg_user, "first_name", "") or "")[:64]

    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM users WHERE user_id = ?", (user_id,))
        if cursor.fetchone():
            cursor.execute(
                """
                UPDATE users
                SET username = CASE WHEN ? != '' THEN ? ELSE username END,
                    first_name = CASE WHEN ? != '' THEN ? ELSE first_name END
                WHERE user_id = ?
                """,
                (uname, uname, fname, fname, user_id),
            )
            return None, ""

        valid_referrer = None
        if referrer_id and referrer_id != user_id:
            cursor.execute(
                "SELECT 1 FROM users WHERE user_id = ? AND COALESCE(is_banned, 0) = 0",
                (referrer_id,),
            )
            if cursor.fetchone():
                valid_referrer = referrer_id

        cursor.execute(
            """
            INSERT OR IGNORE INTO users (
                user_id, username, first_name, free_limit, is_premium,
                pro_tier, pro_until, is_adult, is_banned,
                referred_by, referrals_count, ref_credited, gender
            )
            VALUES (?, ?, ?, ?, 0, 0, 0, 0, 0, ?, 0, 0, 'm')
            """,
            (user_id, uname, fname, DEFAULT_FREE_LIMIT, valid_referrer),
        )
        return None, ""


def credit_referral_on_first_scan(user_id):
    now = int(time.time())
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT referred_by, COALESCE(ref_credited, 0)
            FROM users WHERE user_id = ?
            """,
            (user_id,),
        )
        u_row = cursor.fetchone()
        if not u_row or not u_row[0] or u_row[1]:
            return None, ""

        referrer_id = int(u_row[0])
        if referrer_id == user_id:
            cursor.execute("UPDATE users SET ref_credited = 1 WHERE user_id = ?", (user_id,))
            return None, ""

        cursor.execute(
            """
            UPDATE users
            SET ref_credited = 1
            WHERE user_id = ? AND COALESCE(ref_credited, 0) = 0
            """,
            (user_id,),
        )
        if cursor.rowcount == 0:
            return None, ""

        cursor.execute(
            """
            SELECT COALESCE(is_banned, 0), COALESCE(referrals_count, 0),
                   COALESCE(ref_milestone_claimed, 0), COALESCE(pro_tier, 0),
                   COALESCE(pro_until, 0), COALESCE(pro_source, '')
            FROM users WHERE user_id = ?
            """,
            (referrer_id,),
        )
        ref_row = cursor.fetchone()
        if not ref_row or ref_row[0]:
            return None, ""

        if REFERRAL_BONUS > 0:
            cursor.execute(
                """
                UPDATE users
                SET free_limit = free_limit + ?,
                    referrals_count = COALESCE(referrals_count, 0) + 1
                WHERE user_id = ?
                """,
                (REFERRAL_BONUS, referrer_id),
            )
        else:
            cursor.execute(
                """
                UPDATE users
                SET referrals_count = COALESCE(referrals_count, 0) + 1
                WHERE user_id = ?
                """,
                (referrer_id,),
            )

        new_refs = int(ref_row[1]) + 1
        claimed = int(ref_row[2])
        cur_tier = int(ref_row[3])
        cur_until = int(ref_row[4])
        cur_source = (ref_row[5] or "").strip().lower()

        with _plans_lock:
            paid_sources = {"pro24h", "pro7", "pro14", "pro30", "pro180"} | set(PLANS.keys())
        had_active_paid = (
            cur_tier in (1, 3)
            and cur_until > now
            and cur_source in paid_sources
        )
        milestone_notes = []
        new_claimed = claimed
        for req_refs, pro_days in REF_MILESTONES:
            if new_refs >= req_refs and claimed < req_refs:
                new_claimed = req_refs
                if cur_tier == 2:
                    bonus_scans = max(2, pro_days)
                    cursor.execute(
                        "UPDATE users SET free_limit = free_limit + ? WHERE user_id = ?",
                        (bonus_scans, referrer_id),
                    )
                    milestone_notes.append(
                        f"🏆 Ступень <b>{req_refs} друзей</b>: +{bonus_scans} доп. сканов (у тебя уже PRO Навсегда)!"
                    )
                else:
                    base = max(now, cur_until) if cur_tier in (1, 3) else now
                    cur_until = base + pro_days * 86400
                    cur_tier = 1
                    new_source = cur_source if had_active_paid else "ref"
                    cursor.execute(
                        """
                        UPDATE users
                        SET is_premium = 1, pro_tier = 1, pro_until = ?,
                            pro_source = ?, pro_reminded_until = 0,
                            daily_used = 0, daily_reset_date = ''
                        WHERE user_id = ?
                        """,
                        (cur_until, new_source, referrer_id),
                    )
                    milestone_notes.append(
                        f"🏆 Ступень <b>{req_refs} друзей</b>: активирован <b>PRO на {pro_days} дн.</b> (до {format_date_from_ts(cur_until)})!"
                    )
        if new_claimed > claimed:
            cursor.execute(
                "UPDATE users SET ref_milestone_claimed = ? WHERE user_id = ?",
                (new_claimed, referrer_id),
            )

        return referrer_id, "\n".join(milestone_notes)


def get_pending_referrals_count(user_id):
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT COUNT(*) FROM users
            WHERE referred_by = ? AND COALESCE(ref_credited, 0) = 0
            """,
            (user_id,),
        )
        row = c.fetchone()
    return int(row[0]) if row else 0


def resolve_target_user(identifier):
    raw = (identifier or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)

    uname = raw.lstrip("@").lower()
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT user_id FROM users WHERE LOWER(username) = ? LIMIT 1",
            (uname,),
        )
        row = cursor.fetchone()
        return row[0] if row else None


def is_user_banned(user_id):
    if is_admin(user_id):
        return False
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT COALESCE(is_banned, 0) FROM users WHERE user_id = ?",
            (user_id,),
        )
        row = cursor.fetchone()
        return bool(row and row[0])


def record_user_scan_stats(user_id, score=None, scan_increment=1):
    today = get_today_str()
    delta = None
    inc = max(1, int(scan_increment))
    with db_conn() as conn:
        cursor = conn.cursor()
        if score is not None:
            new_score = round(float(score), 1)
            cursor.execute(
                "SELECT COALESCE(last_score, 0.0), COALESCE(best_score, 0.0) FROM users WHERE user_id = ?",
                (user_id,),
            )
            row = cursor.fetchone()
            prev_last = float(row[0]) if row else 0.0
            if prev_last <= 0.0 and row and float(row[1]) > 0.0:
                prev_last = float(row[1])
            if prev_last > 0.0:
                delta = round(new_score - prev_last, 1)

            cursor.execute(
                """
                UPDATE users
                SET scans_count = COALESCE(scans_count, 0) + ?,
                    prev_score = ?,
                    last_score = ?,
                    best_score = MAX(COALESCE(best_score, 0.0), ?)
                WHERE user_id = ?
                """,
                (inc, prev_last, new_score, new_score, user_id),
            )
        else:
            cursor.execute(
                "UPDATE users SET scans_count = COALESCE(scans_count, 0) + ? WHERE user_id = ?",
                (inc, user_id),
            )
        cursor.execute(
            """
            INSERT INTO daily_stats (day, scans) VALUES (?, ?)
            ON CONFLICT(day) DO UPDATE SET scans = scans + ?
            """,
            (today, inc, inc),
        )
    return delta


def get_user_profile_stats(user_id):
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT COALESCE(scans_count, 0), COALESCE(best_score, 0.0),
                   COALESCE(referrals_count, 0), COALESCE(username, ''),
                   COALESCE(first_name, ''), COALESCE(is_banned, 0),
                   COALESCE(last_score, 0.0), COALESCE(prev_score, 0.0)
            FROM users WHERE user_id = ?
            """,
            (user_id,),
        )
        row = cursor.fetchone()
        if not row:
            return 0, 0.0, 0, "", "", False, 0.0, 0.0
        return row[0], row[1], row[2], row[3], row[4], bool(row[5]), row[6], row[7]


def get_user_access(user_id):
    now = int(time.time())
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT free_limit, COALESCE(pro_tier, 0), COALESCE(pro_until, 0), is_adult, is_premium
            FROM users WHERE user_id = ?
            """,
            (user_id,),
        )
        row = cursor.fetchone()

        if not row:
            cursor.execute(
                """
                INSERT OR IGNORE INTO users (
                    user_id, free_limit, is_premium, pro_tier, pro_until, is_adult, referrals_count, ref_credited, gender
                )
                VALUES (?, ?, 0, 0, 0, 0, 0, 0, 'm')
                """,
                (user_id, DEFAULT_FREE_LIMIT),
            )
            return DEFAULT_FREE_LIMIT, 0, 0, False

        free_limit, pro_tier, pro_until, is_adult, is_premium = row

        if pro_tier == 0 and is_premium == 1:
            pro_tier = 2
            cursor.execute(
                "UPDATE users SET pro_tier = 2, pro_until = 0 WHERE user_id = ?",
                (user_id,),
            )
        if pro_tier in (1, 3) and pro_until > 0 and now >= pro_until:
            pro_tier = 0
            pro_until = 0
            cursor.execute(
                "UPDATE users SET is_premium = 0, pro_tier = 0, pro_until = 0, pro_source = '', pro_daily_limit = 0, pro_reminded_until = 0, daily_used = 0, daily_reset_date = '' WHERE user_id = ?",
                (user_id,),
            )

        return free_limit, pro_tier, pro_until, bool(is_adult)


def get_pro_daily_limit_for_tier(pro_tier):
    if pro_tier == 2:
        return PRO_LIFE_DAILY_LIMIT
    if pro_tier == 1:
        return PRO30_DAILY_LIMIT
    if pro_tier == 3:
        return PRO7_DAILY_LIMIT
    return 0


def get_user_pro_daily_limit(user_id, pro_tier):
    base_limit = get_pro_daily_limit_for_tier(pro_tier)
    if pro_tier <= 0:
        return 0
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT COALESCE(pro_daily_limit, 0) FROM users WHERE user_id = ?", (user_id,))
        row = c.fetchone()
    custom = int(row[0]) if row and row[0] else 0
    return custom if custom > 0 else base_limit


def get_pro_remaining_today(user_id, pro_tier):
    limit = get_user_pro_daily_limit(user_id, pro_tier)
    if limit <= 0:
        return 0
    today = get_today_str()
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            "SELECT COALESCE(daily_used, 0), COALESCE(daily_reset_date, '') FROM users WHERE user_id = ?",
            (user_id,),
        )
        row = c.fetchone()
    if not row:
        return limit
    used_today = int(row[0]) if row[1] == today else 0
    return max(0, limit - used_today)


def set_user_adult(user_id):
    ensure_user(user_id)
    with db_conn() as conn:
        conn.cursor().execute(
            "UPDATE users SET is_adult = 1 WHERE user_id = ?",
            (user_id,),
        )


def grant_pro_seconds_to_user(user_id, duration_sec, source="admin", tier=1, daily_limit=0):
    ensure_user(user_id)
    now = int(time.time())
    sec = max(60, int(duration_sec))
    dl = max(0, int(daily_limit))

    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT COALESCE(pro_tier, 0), COALESCE(pro_until, 0),
                   LOWER(COALESCE(pro_source, '')), COALESCE(pro_daily_limit, 0)
            FROM users WHERE user_id = ?
            """,
            (user_id,),
        )
        row = c.fetchone()
        cur_tier = int(row[0]) if row else 0
        cur_until = int(row[1]) if row else 0
        cur_source = row[2] if row else ""
        cur_dl = int(row[3]) if row else 0

        if cur_tier == 2:
            return False, 0

        is_active_timed = cur_tier in (1, 3) and cur_until > now
        base = max(now, cur_until) if is_active_timed else now
        new_until = base + sec

        eff_cur_dl = cur_dl if cur_dl > 0 else get_pro_daily_limit_for_tier(cur_tier)
        eff_new_dl = dl if dl > 0 else get_pro_daily_limit_for_tier(tier)
        if is_active_timed and eff_cur_dl > eff_new_dl:
            final_tier = cur_tier
            final_dl = cur_dl
        else:
            final_tier = tier
            final_dl = dl

        with _plans_lock:
            paid_sources = {"pro24h", "pro7", "pro14", "pro30", "pro180"} | set(PLANS.keys())
        keep_paid = is_active_timed and cur_source in paid_sources and source in ("ref", "promo", "admin", "op_reward")
        final_source = cur_source if keep_paid else source

        c.execute(
            """
            UPDATE users
            SET is_premium = 1, pro_tier = ?, pro_until = ?,
                pro_source = ?, pro_daily_limit = ?, pro_reminded_until = 0,
                daily_used = 0, daily_reset_date = ''
            WHERE user_id = ?
            """,
            (final_tier, new_until, final_source, final_dl, user_id),
        )
    return True, new_until


def apply_plan_to_user(user_id, plan_id):
    plan = get_plan_any(plan_id)
    if not plan:
        return
    ensure_user(user_id)
    ptype = plan["type"]
    custom_dl = int(plan.get("daily_limit") or 0)

    if ptype == "pro_life":
        with db_conn() as conn:
            conn.cursor().execute(
                """
                UPDATE users
                SET is_premium = 1, pro_tier = 2, pro_until = 0,
                    pro_source = ?, pro_daily_limit = ?, pro_reminded_until = 0,
                    daily_used = 0, daily_reset_date = ''
                WHERE user_id = ?
                """,
                (plan_id, custom_dl, user_id),
            )
    elif ptype in ("pro30", "pro7", "pro_days", "pro_hours"):
        dur_sec = (
            max(1, int(plan["amount"])) * 3600
            if ptype == "pro_hours"
            else max(1, int(plan["amount"])) * 86400
        )
        target_tier = 3 if ptype == "pro7" else 1
        grant_pro_seconds_to_user(
            user_id,
            dur_sec,
            source=plan_id,
            tier=target_tier,
            daily_limit=custom_dl,
        )
    else:
        with db_conn() as conn:
            conn.cursor().execute(
                "UPDATE users SET free_limit = free_limit + ? WHERE user_id = ?",
                (max(1, int(plan["amount"])), user_id),
            )


def fetch_expiring_pro_users(window_sec=PRO_REMINDER_WINDOW):
    now = int(time.time())
    upper = now + int(window_sec)
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT user_id, COALESCE(pro_tier, 0), COALESCE(pro_until, 0)
            FROM users
            WHERE COALESCE(is_banned, 0) = 0
              AND COALESCE(pro_tier, 0) IN (1, 3)
              AND COALESCE(pro_until, 0) > ?
              AND pro_until <= ?
              AND COALESCE(pro_reminded_until, 0) != pro_until
            LIMIT 200
            """,
            (now + 60, upper),
        )
        return c.fetchall()


def mark_pro_reminded(user_id, pro_until):
    with db_conn() as conn:
        conn.cursor().execute(
            "UPDATE users SET pro_reminded_until = ? WHERE user_id = ?",
            (int(pro_until), int(user_id)),
        )


def save_crypto_invoice(invoice_id, user_id, plan_id, promo_code, rub_amount, pay_url, expires_at):
    now = int(time.time())
    with db_conn() as conn:
        conn.cursor().execute(
            """
            INSERT OR REPLACE INTO crypto_payments (
                invoice_id, user_id, plan_id, promo_code, rub_amount,
                status, pay_url, expires_at, created_at, paid_at
            )
            VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, 0)
            """,
            (
                int(invoice_id),
                int(user_id),
                plan_id,
                (promo_code or "").strip().upper(),
                int(rub_amount),
                pay_url or "",
                int(expires_at),
                now,
            ),
        )


def get_crypto_invoice_by_id(invoice_id):
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT invoice_id, user_id, plan_id, COALESCE(promo_code, ''), rub_amount,
                   status, COALESCE(pay_url, ''), COALESCE(expires_at, 0)
            FROM crypto_payments
            WHERE invoice_id = ?
            """,
            (int(invoice_id),),
        )
        return c.fetchone()


def get_active_crypto_invoices_for_user(user_id):
    now = int(time.time())
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT invoice_id, plan_id, COALESCE(promo_code, ''), rub_amount,
                   COALESCE(pay_url, ''), COALESCE(expires_at, 0)
            FROM crypto_payments
            WHERE user_id = ? AND status = 'active' AND expires_at > ?
            ORDER BY created_at DESC
            """,
            (user_id, now),
        )
        return c.fetchall()


def fetch_active_crypto_invoices_for_poller():
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT invoice_id, COALESCE(expires_at, 0)
            FROM crypto_payments
            WHERE status = 'active'
            ORDER BY created_at ASC
            LIMIT 200
            """
        )
        return c.fetchall()


def mark_crypto_invoice_paid(invoice_id):
    now = int(time.time())
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT user_id, plan_id, COALESCE(promo_code, ''), rub_amount
            FROM crypto_payments
            WHERE invoice_id = ? AND status = 'active'
            """,
            (int(invoice_id),),
        )
        row = c.fetchone()
        if not row:
            return None
        c.execute(
            """
            UPDATE crypto_payments
            SET status = 'paid', paid_at = ?
            WHERE invoice_id = ? AND status = 'active'
            """,
            (now, int(invoice_id)),
        )
        if c.rowcount == 0:
            return None
        return row[0], row[1], row[2], row[3]


def mark_crypto_invoice_status(invoice_id, new_status):
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            "UPDATE crypto_payments SET status = ? WHERE invoice_id = ? AND status = 'active'",
            (new_status, int(invoice_id)),
        )
        return c.rowcount > 0


def record_stars_payment(charge_id, user_id, plan_id, amount):
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR IGNORE INTO stars_payments (charge_id, user_id, plan_id, amount)
            VALUES (?, ?, ?, ?)
            """,
            (charge_id, user_id, plan_id, amount),
        )
        return cursor.rowcount > 0


def try_consume_scan(user_id):
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE users
            SET free_limit = free_limit - 1
            WHERE user_id = ?
              AND COALESCE(pro_tier, 0) = 0
              AND free_limit > 0
            """,
            (user_id,),
        )
        return cursor.rowcount > 0


def try_consume_extra_scan(user_id):
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE users
            SET free_limit = free_limit - 1
            WHERE user_id = ?
              AND free_limit > 0
            """,
            (user_id,),
        )
        return cursor.rowcount > 0


def refund_scan(user_id, count=1):
    amt = max(1, int(count))
    with db_conn() as conn:
        conn.cursor().execute(
            "UPDATE users SET free_limit = free_limit + ? WHERE user_id = ?",
            (amt, user_id),
        )


def try_consume_pro_scan(user_id, daily_limit):
    today = get_today_str()
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE users
            SET daily_used = CASE
                    WHEN COALESCE(daily_reset_date, '') = ? THEN COALESCE(daily_used, 0) + 1
                    ELSE 1
                END,
                daily_reset_date = ?
            WHERE user_id = ?
              AND COALESCE(pro_tier, 0) > 0
              AND (COALESCE(daily_reset_date, '') != ? OR COALESCE(daily_used, 0) < ?)
            """,
            (today, today, user_id, today, daily_limit),
        )
        return cursor.rowcount > 0


def refund_pro_scan(user_id, count=1):
    today = get_today_str()
    amt = max(1, int(count))
    with db_conn() as conn:
        conn.cursor().execute(
            """
            UPDATE users
            SET daily_used = MAX(0, COALESCE(daily_used, 0) - ?)
            WHERE user_id = ? AND COALESCE(daily_reset_date, '') = ?
            """,
            (amt, user_id, today),
        )


def try_consume_battle_scans(user_id, pro_tier, daily_limit, cost=BATTLE_SCAN_COST):
    cost = max(1, int(cost))
    today = get_today_str()
    with db_conn() as conn:
        c = conn.cursor()
        if pro_tier <= 0:
            c.execute(
                """
                UPDATE users
                SET free_limit = free_limit - ?
                WHERE user_id = ?
                  AND COALESCE(pro_tier, 0) = 0
                  AND free_limit >= ?
                """,
                (cost, user_id, cost),
            )
            if c.rowcount > 0:
                return True, 0, cost
            return False, 0, 0

        c.execute(
            "SELECT free_limit, COALESCE(daily_used, 0), COALESCE(daily_reset_date, '') FROM users WHERE user_id = ?",
            (user_id,),
        )
        row = c.fetchone()
        if not row:
            return False, 0, 0
        free_lim, d_used, d_date = row
        used_today = d_used if d_date == today else 0
        pro_rem = max(0, daily_limit - used_today)
        take_pro = min(pro_rem, cost)
        take_extra = cost - take_pro
        if free_lim < take_extra:
            return False, 0, 0

        c.execute(
            """
            UPDATE users
            SET daily_used = CASE
                    WHEN COALESCE(daily_reset_date, '') = ? THEN COALESCE(daily_used, 0) + ?
                    ELSE ?
                END,
                daily_reset_date = CASE WHEN ? > 0 THEN ? ELSE daily_reset_date END,
                free_limit = free_limit - ?
            WHERE user_id = ?
              AND COALESCE(pro_tier, 0) > 0
              AND free_limit >= ?
              AND (CASE WHEN COALESCE(daily_reset_date, '') = ? THEN COALESCE(daily_used, 0) ELSE 0 END) + ? <= ?
            """,
            (
                today,
                take_pro,
                take_pro,
                take_pro,
                today,
                take_extra,
                user_id,
                take_extra,
                today,
                take_pro,
                daily_limit,
            ),
        )
        if c.rowcount > 0:
            return True, take_pro, take_extra
        return False, 0, 0


def refund_battle_scans(user_id, consumed_pro, consumed_extra):
    if consumed_pro > 0:
        refund_pro_scan(user_id, count=consumed_pro)
    if consumed_extra > 0:
        refund_scan(user_id, count=consumed_extra)


def cache_get(photo_hash):
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT scores_text, full_text, card_image, COALESCE(card_file_id, ''),
                   COALESCE(growth_plan, ''), COALESCE(share_file_id, ''),
                   COALESCE(metrics_json, ''), COALESCE(source_file_id, '')
            FROM photo_cache WHERE photo_hash = ?
            """,
            (photo_hash,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        cursor.execute(
            "UPDATE photo_cache SET last_used = CURRENT_TIMESTAMP WHERE photo_hash = ?",
            (photo_hash,),
        )
        return row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7]


def cache_put(
    photo_hash,
    scores_text,
    full_text,
    card_image=None,
    card_file_id="",
    metrics_json="",
    source_file_id="",
    reset_derived=False,
):
    stored_blob = None if card_file_id else card_image
    with db_conn() as conn:
        cursor = conn.cursor()
        if reset_derived:
            cursor.execute(
                """
                INSERT OR REPLACE INTO photo_cache (
                    photo_hash, scores_text, full_text, card_image, card_file_id,
                    growth_plan, share_file_id, metrics_json, source_file_id, last_used
                )
                VALUES (
                    ?, ?, ?, ?, ?, '', '', ?,
                    CASE WHEN ? != '' THEN ? ELSE COALESCE((SELECT source_file_id FROM photo_cache WHERE photo_hash = ?), '') END,
                    CURRENT_TIMESTAMP
                )
                """,
                (
                    photo_hash,
                    scores_text,
                    full_text,
                    stored_blob,
                    card_file_id or "",
                    metrics_json or "",
                    source_file_id or "",
                    source_file_id or "",
                    photo_hash,
                ),
            )
        else:
            cursor.execute(
                """
                INSERT OR REPLACE INTO photo_cache (
                    photo_hash, scores_text, full_text, card_image, card_file_id,
                    growth_plan, share_file_id, metrics_json, source_file_id, last_used
                )
                VALUES (
                    ?, ?, ?, ?, ?,
                    COALESCE((SELECT growth_plan FROM photo_cache WHERE photo_hash = ?), ''),
                    COALESCE((SELECT share_file_id FROM photo_cache WHERE photo_hash = ?), ''),
                    ?,
                    CASE WHEN ? != '' THEN ? ELSE COALESCE((SELECT source_file_id FROM photo_cache WHERE photo_hash = ?), '') END,
                    CURRENT_TIMESTAMP
                )
                """,
                (
                    photo_hash,
                    scores_text,
                    full_text,
                    stored_blob,
                    card_file_id or "",
                    photo_hash,
                    photo_hash,
                    metrics_json or "",
                    source_file_id or "",
                    source_file_id or "",
                    photo_hash,
                ),
            )
        cursor.execute(
            """
            DELETE FROM photo_cache
            WHERE photo_hash NOT IN (
                SELECT photo_hash
                FROM photo_cache
                ORDER BY last_used DESC
                LIMIT ?
            )
            """,
            (PHOTO_CACHE_LIMIT,),
        )


def cache_clear_all():
    with db_conn() as conn:
        c = conn.cursor()
        cnt = c.execute("SELECT COUNT(*) FROM photo_cache").fetchone()[0]
        c.execute("DELETE FROM photo_cache")
    return int(cnt)


def cache_set_growth_plan(photo_hash, growth_plan):
    with db_conn() as conn:
        conn.cursor().execute(
            "UPDATE photo_cache SET growth_plan = ?, last_used = CURRENT_TIMESTAMP WHERE photo_hash = ?",
            (growth_plan, photo_hash),
        )


def cache_set_share_file_id(photo_hash, share_file_id):
    with db_conn() as conn:
        conn.cursor().execute(
            "UPDATE photo_cache SET share_file_id = ?, last_used = CURRENT_TIMESTAMP WHERE photo_hash = ?",
            (share_file_id, photo_hash),
        )


def cache_set_card_file_id(photo_hash, card_file_id):
    if not card_file_id:
        return
    with db_conn() as conn:
        conn.cursor().execute(
            "UPDATE photo_cache SET card_file_id = ?, card_image = NULL, last_used = CURRENT_TIMESTAMP WHERE photo_hash = ?",
            (card_file_id, photo_hash),
        )


def calc_discounted_price(amount, discount_pct):
    if discount_pct <= 0:
        return int(amount)
    return max(1, int(round(amount * (100 - discount_pct) / 100.0)))


def parse_promo_reward_token(tok):
    s = (tok or "").strip().lower()
    if not s:
        return None, 0, ""

    m_pct = re.fullmatch(r"(\d{1,2})%", s)
    if m_pct:
        val = int(m_pct.group(1))
        return ("discount", val, "") if 1 <= val <= 95 else (None, 0, "")

    m_scans = re.fullmatch(r"(\d{1,4})(?:скан(?:а|ов)?|scans?|s)", s)
    if m_scans:
        val = int(m_scans.group(1))
        return ("scans", val, "") if 1 <= val <= 5000 else (None, 0, "")

    if s in ("навсегда", "пронавсегда", "премнавсегда", "pro_life", "prolife", "life", "forever", "vip_life"):
        return "pro_life", 0, ""

    m_plan = re.fullmatch(r"(?:тариф|plan)[:=_]([a-z0-9_]{2,24})", s)
    if m_plan:
        pid = m_plan.group(1)
        if get_plan_any(pid):
            return "plan", 0, pid
        return None, 0, ""

    m_pro_legacy = re.fullmatch(r"(\d{1,4})(?:pro|про|прем)", s)
    if m_pro_legacy:
        val = int(m_pro_legacy.group(1))
        if 1 <= val <= 3650:
            return "pro_sec", val * 86400, ""
        return None, 0, ""

    m_pro_dur = re.fullmatch(
        r"(?:(?:pro|про|прем|vip)[:_\-]?)?(\d{1,5})(м|мин|m|min|ч|час|часа|часов|h|hr|д|дн|дня|дней|d|day|days|н|нед|недели|недель|w|week|weeks|мес|месяц|месяца|месяцев|mo|mon|month|months)",
        s,
    )
    if m_pro_dur:
        val = int(m_pro_dur.group(1))
        unit = m_pro_dur.group(2)
        if val <= 0:
            return None, 0, ""
        if unit in ("м", "мин", "m", "min"):
            secs = val * 60
        elif unit in ("ч", "час", "часа", "часов", "h", "hr"):
            secs = val * 3600
        elif unit in ("н", "нед", "недели", "недель", "w", "week", "weeks"):
            secs = val * 7 * 86400
        elif unit in ("мес", "месяц", "месяца", "месяцев", "mo", "mon", "month", "months"):
            secs = val * 30 * 86400
        else:
            secs = val * 86400
        return "pro_sec", min(secs, 3650 * 86400), ""

    return None, 0, ""


def parse_promo_duration_token(tok):
    s = (tok or "").strip().lower()
    m = re.fullmatch(
        r"(\d{1,5})(м|мин|m|min|ч|час|часа|часов|h|hr|д|дн|дня|дней|d|day|days|н|нед|w|week|мес|mo|month)",
        s,
    )
    if not m:
        return None
    val = int(m.group(1))
    unit = m.group(2)
    if val <= 0:
        return None
    if unit in ("м", "мин", "m", "min"):
        secs = val * 60
    elif unit in ("ч", "час", "часа", "часов", "h", "hr"):
        secs = val * 3600
    elif unit in ("н", "нед", "w", "week"):
        secs = val * 7 * 86400
    elif unit in ("мес", "mo", "month"):
        secs = val * 30 * 86400
    else:
        secs = val * 86400
    return min(secs, 3650 * 86400)


def format_promo_reward(promo_type, value, extra_data=""):
    if promo_type == "discount":
        return f"скидка {value}%"
    if promo_type == "scans":
        return f"+{value} сканов"
    if promo_type == "pro_life":
        return "PRO Навсегда"
    if promo_type == "pro_sec":
        return f"PRO на {format_duration_human(value)}"
    if promo_type == "plan":
        plan = get_plan_any(extra_data)
        return f"тариф «{plan['title']}»" if plan else f"тариф {extra_data}"
    return f"PRO на {value} дн."


def create_promocode_db(code, promo_type, value, max_uses=0, duration_sec=0, extra_data=""):
    code_up = code.strip().upper()
    expires_at = int(time.time()) + duration_sec if duration_sec > 0 else 0
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("DELETE FROM promo_uses WHERE code = ?", (code_up,))
        c.execute(
            """
            INSERT OR REPLACE INTO promocodes (
                code, promo_type, value, max_uses, used_count,
                expires_at, is_active, extra_data, created_at
            )
            VALUES (?, ?, ?, ?, 0, ?, 1, ?, CURRENT_TIMESTAMP)
            """,
            (code_up, promo_type, int(value), int(max_uses), expires_at, (extra_data or "").strip()),
        )
    return expires_at


def deactivate_promocode_db(code):
    code_up = code.strip().upper()
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("UPDATE promocodes SET is_active = 0 WHERE code = ?", (code_up,))
        updated = c.rowcount > 0
        c.execute("UPDATE users SET active_promo = '' WHERE active_promo = ?", (code_up,))
        return updated


def list_promocodes_db(limit=25):
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT code, promo_type, value, max_uses, used_count,
                   expires_at, is_active, COALESCE(extra_data, '')
            FROM promocodes
            ORDER BY is_active DESC, created_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        return c.fetchall()


def validate_discount_promo_for_user(user_id, code, ignore_active_crypto=False):
    code_up = (code or "").strip().upper()
    if not code_up:
        return 0
    now = int(time.time())
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT promo_type, value, max_uses, used_count, expires_at, is_active
            FROM promocodes WHERE code = ?
            """,
            (code_up,),
        )
        row = c.fetchone()
        if not row:
            return 0
        ptype, val, max_uses, used_cnt, exp_at, is_act = row
        if not is_act or ptype != "discount":
            return 0
        if exp_at > 0 and now >= exp_at:
            return 0
        if max_uses > 0 and used_cnt >= max_uses:
            return 0
        c.execute("SELECT 1 FROM promo_uses WHERE code = ? AND user_id = ?", (code_up, user_id))
        if c.fetchone():
            return 0
        if not ignore_active_crypto:
            c.execute(
                """
                SELECT 1 FROM crypto_payments
                WHERE user_id = ?
                  AND promo_code = ?
                  AND status = 'active'
                  AND expires_at > ?
                LIMIT 1
                """,
                (user_id, code_up, now),
            )
            if c.fetchone():
                return 0
        return int(val)


def get_promo_discount_value_raw(code):
    code_up = (code or "").strip().upper()
    if not code_up:
        return 0
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT promo_type, value FROM promocodes WHERE code = ?", (code_up,))
        row = c.fetchone()
        if row and row[0] == "discount":
            return int(row[1])
        return 0


def get_user_active_discount(user_id, ignore_active_crypto=False):
    now = int(time.time())
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT COALESCE(active_promo, '') FROM users WHERE user_id = ?", (user_id,))
        row = c.fetchone()
        code = (row[0] if row else "").strip().upper()
    if not code:
        return "", 0
    pct = validate_discount_promo_for_user(
        user_id, code, ignore_active_crypto=ignore_active_crypto
    )
    if pct <= 0:
        with db_conn() as conn:
            c = conn.cursor()
            c.execute(
                """
                SELECT 1 FROM crypto_payments
                WHERE user_id = ? AND promo_code = ? AND status = 'active' AND expires_at > ?
                LIMIT 1
                """,
                (user_id, code, now),
            )
            if not c.fetchone():
                c.execute("UPDATE users SET active_promo = '' WHERE user_id = ?", (user_id,))
        return "", 0
    return code, pct


def get_plan_pricing(plan_id, user_id=None, explicit_promo=None, ignore_active_crypto=False):
    plan = get_plan_any(plan_id)
    if not plan:
        return {
            "stars": 0,
            "rub": 0,
            "orig_stars": 0,
            "orig_rub": 0,
            "promo_code": "",
            "discount_pct": 0,
        }
    promo_code, pct = "", 0
    if explicit_promo is not None:
        if explicit_promo and user_id is not None:
            pct = validate_discount_promo_for_user(
                user_id, explicit_promo, ignore_active_crypto=ignore_active_crypto
            )
            if pct > 0:
                promo_code = explicit_promo.strip().upper()
    elif user_id is not None:
        promo_code, pct = get_user_active_discount(
            user_id, ignore_active_crypto=ignore_active_crypto
        )

    return {
        "stars": calc_discounted_price(plan["stars"], pct),
        "rub": calc_discounted_price(plan["rub"], pct),
        "orig_stars": plan["stars"],
        "orig_rub": plan["rub"],
        "promo_code": promo_code,
        "discount_pct": pct,
    }


def consume_discount_promo(user_id, code):
    code_up = (code or "").strip().upper()
    if not code_up:
        return
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("INSERT OR IGNORE INTO promo_uses (code, user_id) VALUES (?, ?)", (code_up, user_id))
        if c.rowcount > 0:
            c.execute("UPDATE promocodes SET used_count = used_count + 1 WHERE code = ?", (code_up,))
        c.execute("UPDATE users SET active_promo = '' WHERE user_id = ? AND active_promo = ?", (user_id, code_up))


def activate_promocode_for_user(user_id, raw_code):
    code = (raw_code or "").strip().upper()
    if not re.fullmatch(r"[A-Z0-9_\-]{2,24}", code):
        return False, "", "⚠️ Некорректный формат промокода. Используй только латиницу и цифры."

    ensure_user(user_id)
    now = int(time.time())

    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT promo_type, value, max_uses, used_count,
                   expires_at, is_active, COALESCE(extra_data, '')
            FROM promocodes WHERE code = ?
            """,
            (code,),
        )
        row = c.fetchone()
        if not row:
            return False, "", "❌ Промокод не найден."

        ptype, val, max_uses, used_cnt, exp_at, is_act, extra_data = row
        if not is_act:
            return False, "", "❌ Этот промокод больше не активен."
        if exp_at > 0 and now >= exp_at:
            return False, "", "⏳ Срок действия этого промокода истёк."
        if max_uses > 0 and used_cnt >= max_uses:
            return False, "", "⏳ Лимит активаций этого промокода исчерпан."

        c.execute("SELECT 1 FROM promo_uses WHERE code = ? AND user_id = ?", (code, user_id))
        if c.fetchone():
            return False, "", "ℹ️ Ты уже использовал этот промокод ранее."

        if ptype == "discount":
            c.execute("UPDATE users SET active_promo = ? WHERE user_id = ?", (code, user_id))
            exp_note = f"\nДействует: <b>{format_time_left(exp_at)}</b>" if exp_at > 0 else ""
            return (
                True,
                "discount",
                f"🎉 Промокод <code>{html.escape(code)}</code> применён!\n"
                f"Скидка <b>{val}%</b> активирована на следующую покупку в /buy.{exp_note}",
            )

        if ptype == "scans":
            c.execute("INSERT INTO promo_uses (code, user_id) VALUES (?, ?)", (code, user_id))
            c.execute("UPDATE promocodes SET used_count = used_count + 1 WHERE code = ?", (code,))
            c.execute("UPDATE users SET free_limit = free_limit + ? WHERE user_id = ?", (val, user_id))
            return (
                True,
                "scans",
                f"🎉 Промокод <code>{html.escape(code)}</code> активирован!\n"
                f"На баланс начислено <b>+{val} сканов</b>.",
            )

        if ptype == "pro_life":
            c.execute("SELECT COALESCE(pro_tier, 0) FROM users WHERE user_id = ?", (user_id,))
            urow = c.fetchone()
            if urow and int(urow[0]) == 2:
                return False, "", "💎 У тебя уже активен <b>PRO Навсегда</b> — этот промокод не нужен."
            c.execute("INSERT INTO promo_uses (code, user_id) VALUES (?, ?)", (code, user_id))
            c.execute("UPDATE promocodes SET used_count = used_count + 1 WHERE code = ?", (code,))
            c.execute(
                "UPDATE users SET is_premium = 1, pro_tier = 2, pro_until = 0, pro_source = 'promo', pro_daily_limit = 0, pro_reminded_until = 0, daily_used = 0, daily_reset_date = '' WHERE user_id = ?",
                (user_id,),
            )
            return (
                True,
                "pro_life",
                f"🎉 Промокод <code>{html.escape(code)}</code> активирован!\n"
                f"Выдан <b>💎 PRO Навсегда</b> ({PRO_LIFE_DAILY_LIMIT} сканов/день и все функции).",
            )

        if ptype in ("pro_days", "pro_sec"):
            c.execute("SELECT COALESCE(pro_tier, 0) FROM users WHERE user_id = ?", (user_id,))
            urow = c.fetchone()
            if urow and int(urow[0]) == 2:
                return False, "", "💎 У тебя уже активен <b>PRO Навсегда</b> — этот промокод не нужен."
            c.execute("INSERT INTO promo_uses (code, user_id) VALUES (?, ?)", (code, user_id))
            c.execute("UPDATE promocodes SET used_count = used_count + 1 WHERE code = ?", (code,))
        elif ptype == "plan":
            target_plan = get_plan_any(extra_data)
            if not target_plan:
                return False, "", "⚠️ Тариф этого промокода был удалён."
            if target_plan["type"] in ("pro7", "pro30", "pro_days", "pro_hours", "pro_life"):
                c.execute("SELECT COALESCE(pro_tier, 0) FROM users WHERE user_id = ?", (user_id,))
                urow = c.fetchone()
                if urow and int(urow[0]) == 2:
                    return False, "", "💎 У тебя уже активен <b>PRO Навсегда</b> — этот промокод не нужен."
            c.execute("INSERT INTO promo_uses (code, user_id) VALUES (?, ?)", (code, user_id))
            c.execute("UPDATE promocodes SET used_count = used_count + 1 WHERE code = ?", (code,))
        else:
            return False, "", "⚠️ Неизвестный тип промокода."

    if ptype in ("pro_days", "pro_sec"):
        dur_sec = int(val) if ptype == "pro_sec" else int(val) * 86400
        _, new_until = grant_pro_seconds_to_user(user_id, dur_sec, source="promo", tier=1)
        return (
            True,
            ptype,
            f"🎉 Промокод <code>{html.escape(code)}</code> активирован!\n"
            f"Выдан <b>PRO на {format_duration_human(dur_sec)}</b> (до {format_datetime_from_ts(new_until)}).",
        )

    if ptype == "plan":
        target_plan = get_plan_any(extra_data)
        apply_plan_to_user(user_id, extra_data)
        return (
            True,
            "plan",
            f"🎉 Промокод <code>{html.escape(code)}</code> активирован!\n"
            f"Активирован тариф: <b>{html.escape(target_plan['title'])}</b>.",
        )

    return False, "", "⚠️ Не удалось активировать промокод."


def is_channel_bonus_claimed(user_id):
    cfg = get_op_reward_config()
    cur_wave = int(cfg.get("wave", 1))
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            "SELECT COALESCE(op_reward_claimed_wave, 0), COALESCE(channel_bonus_claimed, 0) FROM users WHERE user_id = ?",
            (user_id,),
        )
        row = c.fetchone()
        if not row:
            return False
        claimed_wave = int(row[0] or 0)
        if claimed_wave == 0 and int(row[1] or 0) == 1:
            claimed_wave = 1
        return claimed_wave >= cur_wave


def is_op_reward_available_for_user(user_id):
    if not is_channel_bonus_enabled():
        return False
    cfg = get_op_reward_config()
    if cfg.get("type") == "none" or int(cfg.get("value", 0)) <= 0:
        return False
    return not is_channel_bonus_claimed(user_id)


def claim_op_reward(user_id):
    cfg = get_op_reward_config()
    rtype = cfg.get("type", "none")
    rval = int(cfg.get("value", 0))
    cur_wave = int(cfg.get("wave", 1))
    if rtype == "none" or rval <= 0:
        return False, ""

    ensure_user(user_id)
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            UPDATE users
            SET channel_bonus_claimed = 1,
                op_reward_claimed_wave = ?
            WHERE user_id = ?
              AND COALESCE(op_reward_claimed_wave, CASE WHEN COALESCE(channel_bonus_claimed, 0) = 1 THEN 1 ELSE 0 END) < ?
            """,
            (cur_wave, user_id, cur_wave),
        )
        if c.rowcount == 0:
            return False, ""

        if rtype == "scans":
            c.execute(
                "UPDATE users SET free_limit = free_limit + ? WHERE user_id = ?",
                (rval, user_id),
            )
            return True, format_op_reward_label(cfg)

    if rtype == "pro_sec":
        granted, new_until = grant_pro_seconds_to_user(
            user_id, rval, source="op_reward", tier=1
        )
        if granted:
            return True, f"PRO на {format_duration_human(rval)} (до {format_datetime_from_ts(new_until)})"
        with db_conn() as conn:
            conn.cursor().execute(
                "UPDATE users SET free_limit = free_limit + 2 WHERE user_id = ?",
                (user_id,),
            )
        return True, "+2 доп. рейта (у тебя уже PRO Навсегда)"

    return False, ""


def claim_channel_bonus(user_id):
    ok, _ = claim_op_reward(user_id)
    return ok
_gemini_local = threading.local()
_font_cache = {}
_font_path_cache = {}
_font_lock = threading.Lock()
_mp_lock = threading.Lock()
_mp_landmarker = None
_mp_init_tried = False


def _font_supports_cyrillic(font_path):
    if not font_path or not os.path.isfile(font_path):
        return False
    try:
        f = ImageFont.truetype(font_path, size=24)
        m_cyr = bytes(f.getmask("Ж"))
        m_lat = bytes(f.getmask("A"))
        m_unk = bytes(f.getmask("\uffff"))
        if not m_cyr or not m_lat:
            return False
        return m_cyr != m_unk
    except Exception:
        return False


def _download_cyrillic_font(bold=False):
    fname = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    fonts_dir = os.path.join(_DB_DIR, "fonts")
    target = os.path.join(fonts_dir, fname)
    if _font_supports_cyrillic(target):
        return target

    urls = (
        [
            "https://cdn.jsdelivr.net/npm/dejavu-fonts-ttf@2.37.3/ttf/DejaVuSans-Bold.ttf",
            "https://github.com/dejavu-fonts/dejavu-fonts/raw/master/ttf/DejaVuSans-Bold.ttf",
            "https://cdn.jsdelivr.net/gh/dejavu-fonts/dejavu-fonts@master/ttf/DejaVuSans-Bold.ttf",
            "https://raw.githubusercontent.com/googlefonts/roboto/main/src/hinted/Roboto-Bold.ttf",
        ]
        if bold
        else [
            "https://cdn.jsdelivr.net/npm/dejavu-fonts-ttf@2.37.3/ttf/DejaVuSans.ttf",
            "https://github.com/dejavu-fonts/dejavu-fonts/raw/master/ttf/DejaVuSans.ttf",
            "https://cdn.jsdelivr.net/gh/dejavu-fonts/dejavu-fonts@master/ttf/DejaVuSans.ttf",
            "https://raw.githubusercontent.com/googlefonts/roboto/main/src/hinted/Roboto-Regular.ttf",
        ]
    )

    try:
        os.makedirs(fonts_dir, exist_ok=True)
    except OSError:
        fonts_dir = tempfile.gettempdir()
        target = os.path.join(fonts_dir, fname)

    for url in urls:
        tmp = target + ".part"
        try:
            resp = requests.get(url, timeout=(10, 30), stream=True)
            resp.raise_for_status()
            with open(tmp, "wb") as out:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        out.write(chunk)
            if os.path.getsize(tmp) > 40_000 and _font_supports_cyrillic(tmp):
                os.replace(tmp, target)
                print(f"[Fonts] Кириллический шрифт загружен: {target}")
                return target
        except Exception as e:
            log_error(f"Не удалось скачать шрифт {url}: {e}")
        finally:
            if os.path.isfile(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return None


def _find_font_path(bold=False):
    b = bool(bold)
    if b in _font_path_cache:
        return _font_path_cache[b]

    local_fname = "DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"
    candidates = [
        os.path.join(_DB_DIR, "fonts", local_fname),
        os.path.join(tempfile.gettempdir(), local_fname),
    ]
    candidates.extend(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ]
        if b
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
        ]
    )

    for path in candidates:
        if _font_supports_cyrillic(path):
            _font_path_cache[b] = path
            return path

    if os.path.isdir("/usr/share/fonts"):
        preferred = (
            ("dejavusans-bold", "liberationsans-bold", "notosans-bold")
            if b
            else ("dejavusans.", "liberationsans-regular", "notosans-regular")
        )
        fallback_sys = None
        for root_dir, _, files in os.walk("/usr/share/fonts"):
            for fn in files:
                low_fn = fn.lower()
                if not low_fn.endswith(".ttf"):
                    continue
                full_p = os.path.join(root_dir, fn)
                if any(p in low_fn for p in preferred) and _font_supports_cyrillic(full_p):
                    _font_path_cache[b] = full_p
                    return full_p
                if (
                    fallback_sys is None
                    and ("sans" in low_fn or "dejavu" in low_fn)
                    and _font_supports_cyrillic(full_p)
                ):
                    fallback_sys = full_p
        if fallback_sys:
            _font_path_cache[b] = fallback_sys
            return fallback_sys

    downloaded = _download_cyrillic_font(bold=b)
    if downloaded:
        _font_path_cache[b] = downloaded
        return downloaded

    return None


def get_font(size, bold=False):
    key = (int(size), bool(bold))
    with _font_lock:
        if key in _font_cache:
            return _font_cache[key]
        path = _find_font_path(bold=bold)
        try:
            font = (
                ImageFont.truetype(path, size=int(size))
                if path
                else ImageFont.load_default(size=int(size))
            )
        except Exception:
            font = ImageFont.load_default()
        _font_cache[key] = font
        return font


def _fit_font(draw, text, max_w, base_size, min_size=8, bold=True):
    sz = int(base_size)
    txt = str(text or "")
    while sz > int(min_size):
        f = get_font(sz, bold=bold)
        if draw.textlength(txt, font=f) <= max_w:
            return f
        sz -= 1
    return get_font(int(min_size), bold=bold)


def _wrap_card_text(draw, text, font, max_width, max_lines=2):
    words = (text or "").split()
    lines = []
    cur = ""
    truncated = False
    for word in words:
        cand = f"{cur} {word}".strip()
        if draw.textlength(cand, font=font) <= max_width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
                if len(lines) >= max_lines:
                    truncated = True
                    cur = ""
                    break
            cur = word
    if cur and len(lines) < max_lines:
        lines.append(cur)
    elif cur:
        truncated = True

    if lines and (truncated or draw.textlength(lines[-1], font=font) > max_width):
        last = lines[-1].rstrip(" ,.;:-")
        while last and draw.textlength(last + "…", font=font) > max_width:
            last = last[:-1].rstrip(" ,.;:-")
        lines[-1] = (last + "…") if last else "…"
    return lines


def download_telegram_image_bytes(file_id):
    finfo = bot.get_file(file_id)
    if getattr(finfo, "file_size", 0) and finfo.file_size > MAX_IMAGE_FILE_SIZE:
        raise ValueError("Файл превышает максимальный размер 15 МБ.")
    data = bot.download_file(finfo.file_path)
    if not data or len(data) > MAX_IMAGE_FILE_SIZE:
        raise ValueError("Некорректный размер изображения.")
    return data


def preprocess_image_bytes(raw_bytes, max_side=1280):
    with io.BytesIO(raw_bytes) as bio, Image.open(bio) as img_raw:
        img = ImageOps.exif_transpose(img_raw)
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            img = img.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
            w, h = img.size
        with io.BytesIO() as out:
            img.save(out, format="JPEG", quality=92, subsampling=0)
            return out.getvalue(), (w, h)


def _ensure_landmarker_model():
    if os.path.isfile(FACE_LANDMARKER_MODEL_PATH) and os.path.getsize(FACE_LANDMARKER_MODEL_PATH) > 1_000_000:
        return FACE_LANDMARKER_MODEL_PATH
    tmp = FACE_LANDMARKER_MODEL_PATH + ".part"
    try:
        os.makedirs(os.path.dirname(FACE_LANDMARKER_MODEL_PATH), exist_ok=True)
        resp = requests.get(FACE_LANDMARKER_MODEL_URL, timeout=(15, 60), stream=True)
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=131072):
                if chunk:
                    f.write(chunk)
        if os.path.getsize(tmp) > 1_000_000:
            os.replace(tmp, FACE_LANDMARKER_MODEL_PATH)
            print(f"[MediaPipe] Модель загружена: {FACE_LANDMARKER_MODEL_PATH}")
            return FACE_LANDMARKER_MODEL_PATH
    except Exception as e:
        log_error(f"Не удалось скачать face_landmarker.task: {e}")
    finally:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return None


def _get_mp_landmarker():
    global _mp_landmarker, _mp_init_tried
    with _mp_lock:
        if _mp_landmarker is not None:
            return _mp_landmarker
        if _mp_init_tried:
            return None
        _mp_init_tried = True
        if mp is None or np is None:
            return None
        model_path = _ensure_landmarker_model()
        if not model_path:
            return None
        try:
            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode
            opts = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=VisionRunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            _mp_landmarker = FaceLandmarker.create_from_options(opts)
            print("[MediaPipe] FaceLandmarker (500 точек) инициализирован.")
            return _mp_landmarker
        except Exception as e:
            log_error(f"Ошибка инициализации MediaPipe FaceLandmarker: {e}")
            return None


def is_mediapipe_available():
    return _get_mp_landmarker() is not None


def _build_500_points_2d(pts_478):
    pts = list(pts_478)
    if len(pts) < 468:
        return pts

    def p(idx):
        return pts[idx]

    glabella = p(9)
    forehead_top = p(10)
    up_dx = forehead_top[0] - glabella[0]
    up_dy = forehead_top[1] - glabella[1]

    brow_arc_indices = [54, 103, 67, 109, 10, 338, 297, 332, 284, 151]
    for idx in brow_arc_indices:
        bx, by = p(idx)
        scale = 0.24 if idx != 151 else 0.42
        pts.append((bx + up_dx * scale, by + up_dy * scale))

    mid_forehead_pairs = [(54, 109), (103, 10), (67, 338), (109, 297), (338, 332), (297, 284)]
    for a, b in mid_forehead_pairs:
        ax, ay = p(a)
        bx, by = p(b)
        pts.append(((ax + bx) * 0.5 + up_dx * 0.12, (ay + by) * 0.5 + up_dy * 0.12))

    extra_pairs = [(234, 172), (454, 397), (127, 132), (356, 361), (172, 152), (397, 152)]
    for a, b in extra_pairs:
        ax, ay = p(a)
        bx, by = p(b)
        pts.append(((ax + bx) * 0.5, (ay + by) * 0.5))

    return pts[:500]


def _classify_face_shape(face_h, cheek_w, forehead_w, jaw_w, fwhr=None, lower_jaw_w=None):
    hw_ratio = face_h / max(1e-5, cheek_w)
    jaw_ratio = jaw_w / max(1e-5, cheek_w)
    fore_ratio = forehead_w / max(1e-5, cheek_w)
    taper_ratio = (lower_jaw_w / max(1e-5, cheek_w)) if lower_jaw_w is not None else None

    if hw_ratio >= 1.41 or (fwhr is not None and fwhr < 1.74 and hw_ratio >= 1.32):
        return "Прямоугольное" if jaw_ratio >= 0.80 else "Вытянутое"
    if hw_ratio <= 1.25:
        if jaw_ratio >= 0.80 and (fwhr is None or fwhr >= 1.84):
            return "Квадратное"
        return "Круглое"
    if jaw_ratio >= 0.83 and fore_ratio >= 0.83 and hw_ratio <= 1.33 and (fwhr is None or fwhr >= 1.84):
        return "Квадратное"
    if jaw_ratio >= 0.82 and hw_ratio > 1.33:
        return "Прямоугольное"
    if fore_ratio <= 0.875 and (jaw_ratio <= 0.80 or (taper_ratio is not None and taper_ratio <= 0.58)):
        return "Ромбовидное"
    if fore_ratio >= 0.88 and jaw_ratio <= 0.77:
        return "Сердцевидное"
    return "Овальное"


def _compute_18pair_symmetry(aligned_pts, cheek_w, yaw_deg):
    mid_indices = [10, 9, 168, 6, 1, 2, 164, 0, 17, 152]
    mid_x = float(np.median([aligned_pts[i][0] for i in mid_indices]))
    scale = max(1e-5, float(cheek_w))

    zone_pairs = {
        "eyes": [(33, 263), (133, 362), (159, 386), (145, 374), (130, 359)],
        "brows": [(70, 300), (105, 334), (107, 336), (46, 276)],
        "nose_mouth": [(64, 294), (98, 327), (61, 291), (37, 267), (84, 314)],
        "contour": [(234, 454), (132, 361), (172, 397), (149, 378)],
    }

    yaw_abs = abs(float(yaw_deg))
    yaw_x_weight = max(0.72, 1.0 - max(0.0, yaw_abs - 3.0) * 0.015)

    zone_scores = {}
    for zname, pairs in zone_pairs.items():
        z_errs = []
        for l_idx, r_idx in pairs:
            lx, ly = aligned_pts[l_idx][0], aligned_pts[l_idx][1]
            rx, ry = aligned_pts[r_idx][0], aligned_pts[r_idx][1]
            dl = abs(mid_x - lx)
            dr = abs(rx - mid_x)
            err_x = abs(dl - dr) / scale * yaw_x_weight
            err_y = abs(ly - ry) / scale * 1.20
            err_total = math.hypot(err_x, err_y)
            z_errs.append(err_total)
        if z_errs:
            z_mean = float(np.mean(z_errs))
            z_p80 = float(np.percentile(z_errs, 80))
            z_comb = 0.6 * z_mean + 0.4 * z_p80
        else:
            z_comb = 0.03
        z_pct = max(68.0, min(97.0, 100.0 - z_comb * 430.0))
        zone_scores[zname] = round(z_pct, 1)

    axis_x = (aligned_pts[10][0] + aligned_pts[168][0]) * 0.5
    mouth_cx = (aligned_pts[0][0] + aligned_pts[17][0]) * 0.5
    nose_yaw_tol = min(0.014, yaw_abs * 0.0011)
    dev_nose = max(0.0, abs(aligned_pts[1][0] - axis_x) / scale - nose_yaw_tol) * yaw_x_weight
    dev_phil = abs(aligned_pts[2][0] - axis_x) / scale * yaw_x_weight
    dev_mouth = abs(mouth_cx - axis_x) / scale * yaw_x_weight
    dev_chin = abs(aligned_pts[152][0] - axis_x) / scale * yaw_x_weight
    axis_dev = 0.30 * dev_nose + 0.15 * dev_phil + 0.25 * dev_mouth + 0.30 * dev_chin
    axis_peak = max(dev_nose, dev_phil, dev_mouth, dev_chin)
    axis_metric = 0.6 * axis_dev + 0.4 * axis_peak
    axis_penalty = min(12.0, max(0.0, axis_metric - 0.007) * 200.0)

    overall = (
        zone_scores["eyes"] * 0.34
        + zone_scores["brows"] * 0.18
        + zone_scores["nose_mouth"] * 0.22
        + zone_scores["contour"] * 0.26
    ) - axis_penalty
    overall = round(max(70.0, min(97.0, overall)), 1)
    return overall, zone_scores


def analyze_face_geometry(image_bytes, gender="m"):
    landmarker = _get_mp_landmarker()
    if landmarker is None or np is None:
        return None

    try:
        with io.BytesIO(image_bytes) as bio, Image.open(bio) as pil_img:
            rgb_img = pil_img.convert("RGB")
            w, h = rgb_img.size
            rgb_arr = np.ascontiguousarray(rgb_img, dtype=np.uint8)

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_arr)
        result = landmarker.detect(mp_img)
        if not result or not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        if len(lms) < 468:
            return None

        pts_px = [(lm.x * w, lm.y * h) for lm in lms]
        pts_norm = [(lm.x, lm.y) for lm in lms]

        l_eye_out = pts_px[33]
        r_eye_out = pts_px[263]
        dx_eye = r_eye_out[0] - l_eye_out[0]
        dy_eye = r_eye_out[1] - l_eye_out[1]
        roll_rad = math.atan2(dy_eye, dx_eye)
        roll_deg = math.degrees(roll_rad)

        cx = (l_eye_out[0] + r_eye_out[0]) * 0.5
        cy = (l_eye_out[1] + r_eye_out[1]) * 0.5
        cos_r = math.cos(-roll_rad)
        sin_r = math.sin(-roll_rad)
        aligned = []
        for x, y in pts_px:
            rx = (x - cx) * cos_r - (y - cy) * sin_r
            ry = (x - cx) * sin_r + (y - cy) * cos_r
            aligned.append((rx, ry))

        def ap(idx):
            return aligned[idx]

        def dist2d(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        cheek_w = abs(ap(454)[0] - ap(234)[0])
        if cheek_w < 30.0:
            return None

        d_l = max(1.0, abs(ap(1)[0] - ap(234)[0]))
        d_r = max(1.0, abs(ap(454)[0] - ap(1)[0]))
        yaw_ratio = (d_r - d_l) / (d_r + d_l)
        yaw_deg = max(-45.0, min(45.0, yaw_ratio * 58.0))

        eye_y = (ap(33)[1] + ap(263)[1]) * 0.5
        mouth_y = (ap(13)[1] + ap(14)[1]) * 0.5
        nose_rel = (ap(1)[1] - eye_y) / max(1.0, mouth_y - eye_y)
        pitch_deg = max(-35.0, min(35.0, (0.58 - nose_rel) * 55.0))

        yaw_comp = 1.0 / max(0.84, math.cos(math.radians(min(28.0, abs(yaw_deg)))))

        interpupil = dist2d(
            ((ap(33)[0] + ap(133)[0]) * 0.5, (ap(33)[1] + ap(133)[1]) * 0.5),
            ((ap(362)[0] + ap(263)[0]) * 0.5, (ap(362)[1] + ap(263)[1]) * 0.5),
        )
        pupil_y = (ap(33)[1] + ap(133)[1] + ap(362)[1] + ap(263)[1]) * 0.25
        upper_lip_top_y = ap(0)[1]
        midface_h = max(1.0, upper_lip_top_y - pupil_y)
        midface_ratio = interpupil / midface_h

        l_lower_brow_y = (ap(52)[1] + ap(65)[1]) * 0.5
        r_lower_brow_y = (ap(282)[1] + ap(295)[1]) * 0.5
        lower_brow_y = (l_lower_brow_y + r_lower_brow_y) * 0.5
        fwhr = (cheek_w * yaw_comp) / max(1.0, upper_lip_top_y - lower_brow_y)

        lt_deg = math.degrees(math.atan2(ap(133)[1] - ap(33)[1], max(1.0, ap(133)[0] - ap(33)[0])))
        rt_deg = math.degrees(math.atan2(ap(362)[1] - ap(263)[1], max(1.0, ap(263)[0] - ap(362)[0])))
        canthal_tilt = (lt_deg + rt_deg) * 0.5

        l_eye_w = dist2d(ap(33), ap(133))
        r_eye_w = dist2d(ap(362), ap(263))
        l_eye_h = (
            abs(ap(145)[1] - ap(159)[1])
            + abs(ap(153)[1] - ap(158)[1])
            + abs(ap(144)[1] - ap(160)[1])
        ) / 3.0
        r_eye_h = (
            abs(ap(374)[1] - ap(386)[1])
            + abs(ap(380)[1] - ap(385)[1])
            + abs(ap(373)[1] - ap(387)[1])
        ) / 3.0
        eye_aspect_ratio = round(
            (l_eye_w / max(1.0, l_eye_h) + r_eye_w / max(1.0, r_eye_h)) * 0.5,
            2,
        )

        esr = interpupil / max(1.0, cheek_w)

        philtrum_h = max(1.0, ap(0)[1] - ap(2)[1])
        chin_h = max(1.0, ap(152)[1] - ap(17)[1])
        chin_philtrum = chin_h / philtrum_h

        glabella_y = (ap(9)[1] + (ap(107)[1] + ap(336)[1]) * 0.5) * 0.5
        mid_third = max(1.0, ap(2)[1] - glabella_y)
        lower_third = max(1.0, ap(152)[1] - ap(2)[1])
        mid_to_lower = mid_third / lower_third

        upper_third = max(1.0, (glabella_y - ap(10)[1]) * 1.32)
        upper_to_mid = upper_third / mid_third

        nose_w = abs(ap(294)[0] - ap(64)[0])
        intercanthal_w = max(1.0, abs(ap(362)[0] - ap(133)[0]))
        nose_intercanthal = nose_w / intercanthal_w

        mouth_w = max(1.0, abs(ap(291)[0] - ap(61)[0]))
        nose_mouth = nose_w / mouth_w

        lip_h = max(1.0, ap(17)[1] - ap(0)[1])
        lip_fullness = lip_h / mouth_w

        brow_gap = max(
            0.5,
            ((ap(159)[1] - l_lower_brow_y) + (ap(386)[1] - r_lower_brow_y)) * 0.5,
        )
        brow_to_eye = brow_gap / max(1.0, interpupil)

        jaw_w = abs(ap(397)[0] - ap(172)[0])
        lower_jaw_w = abs(ap(378)[0] - ap(149)[0])
        forehead_w = abs(ap(284)[0] - ap(54)[0])
        jaw_to_cheek = jaw_w / max(1.0, cheek_w)
        face_h = max(1.0, (ap(152)[1] - ap(10)[1]) * 1.12)
        face_shape = _classify_face_shape(
            face_h,
            cheek_w,
            forehead_w,
            jaw_w,
            fwhr=fwhr,
            lower_jaw_w=lower_jaw_w,
        )

        raw_values = {
            "midface_ratio": midface_ratio,
            "fwhr": fwhr,
            "canthal_tilt": canthal_tilt,
            "esr": esr,
            "chin_philtrum": chin_philtrum,
            "mid_to_lower": mid_to_lower,
            "nose_intercanthal": nose_intercanthal,
            "nose_mouth": nose_mouth,
            "lip_fullness": lip_fullness,
            "brow_to_eye": brow_to_eye,
        }
        metrics = evaluate_mediapipe_metrics(raw_values, gender=gender)
        symmetry_pct, sym_zones = _compute_18pair_symmetry(aligned, cheek_w, yaw_deg)
        bio_score = compute_geometry_biometric_score(
            metrics,
            symmetry_pct,
            jaw_to_cheek=jaw_to_cheek,
            upper_to_mid=upper_to_mid,
            gender=gender,
        )

        pts_500_norm = _build_500_points_2d(pts_norm)
        xs = [p[0] for p in pts_500_norm]
        ys = [p[1] for p in pts_500_norm]
        x0 = max(0.0, min(xs))
        y0 = max(0.0, min(ys))
        x1 = min(1.0, max(xs))
        y1 = min(1.0, max(ys))
        face_bbox = (x0, y0, x1, y1)

        px0, py0 = max(0, int(x0 * w)), max(0, int(y0 * h))
        px1, py1 = min(w, int(x1 * w)), min(h, int(y1 * h))
        face_brightness = 128.0
        if px1 > px0 + 8 and py1 > py0 + 8:
            roi = rgb_arr[py0:py1, px0:px1]
            luma = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
            face_brightness = float(np.mean(luma))

        return {
            "source": "mediapipe",
            "points_count": len(pts_500_norm),
            "metrics": metrics,
            "symmetry_pct": symmetry_pct,
            "symmetry_zones": sym_zones,
            "face_shape": face_shape,
            "jaw_to_cheek": round(jaw_to_cheek, 3),
            "upper_to_mid": round(upper_to_mid, 3),
            "eye_aspect_ratio": eye_aspect_ratio,
            "fwhr_val": round(fwhr, 3),
            "bio_score": bio_score,
            "yaw_deg": round(yaw_deg, 1),
            "pitch_deg": round(pitch_deg, 1),
            "roll_deg": round(roll_deg, 1),
            "cheek_w_px": round(float(cheek_w), 1),
            "face_w_ratio": round(float(x1 - x0), 3),
            "face_h_ratio": round(float(y1 - y0), 3),
            "face_brightness": round(face_brightness, 1),
            "skin_cv": None,
            "face_bbox": face_bbox,
            "pts_500_norm": pts_500_norm,
        }
    except Exception as e:
        log_error(f"analyze_face_geometry: {e}")
        return None


def validate_front_photo_quality(image_bytes, geom):
    if is_mediapipe_available() and geom is None:
        return (
            False,
            "Лицо не распознано (сильно перекрыто, размыто или человек не смотрит в камеру). "
            "Пришли чёткое фото анфас без очков и перекрытий.",
        )
    if not geom:
        return True, ""

    yaw_abs = abs(float(geom.get("yaw_deg", 0.0)))
    if yaw_abs > 22.0:
        return (
            False,
            f"Слишком сильный поворот головы ({yaw_abs:.0f}°). "
            "Для точного замера по 500 точкам смотри прямо в камеру (анфас).",
        )

    pitch_abs = abs(float(geom.get("pitch_deg", 0.0)))
    if pitch_abs > 26.0:
        return (
            False,
            "Слишком сильный наклон головы вверх или вниз. "
            "Держи камеру на уровне глаз и голову ровно.",
        )

    cheek_px = float(geom.get("cheek_w_px", 200.0))
    fw_r = float(geom.get("face_w_ratio", 0.5))
    fh_r = float(geom.get("face_h_ratio", 0.5))
    if cheek_px < 72.0 or (fw_r < 0.14 and fh_r < 0.18):
        return (
            False,
            "Лицо слишком мелкое или далеко от камеры. "
            "Пришли более крупный портрет по плечи в хорошем разрешении.",
        )

    bright = float(geom.get("face_brightness", 128.0))
    if bright < 34.0:
        return (
            False,
            "Фото слишком тёмное — черты лица и кожа плохо различимы. "
            "Сделай фото при ровном дневном или фронтальном свете.",
        )
    if bright > 244.0:
        return (
            False,
            "Лицо сильно пересвечено — рельеф черт не читается. "
            "Пришли фото без жёсткой вспышки и пересвета.",
        )

    return True, ""


def format_geometry_for_prompt(geom):
    if not geom:
        return ""
    sym_val = float(geom.get("symmetry_pct", 86.0))
    if sym_val < 81.0:
        sym_hint = "(ниже 81% — заметная асимметрия, учитывай при оценке Гармонии и Пропорций)"
    else:
        sym_hint = "(83–91% — нормальный уровень, включая моделей; НЕ снижай за это Гармонию и итог)"

    lines = [
        f"СПРАВОЧНЫЕ 2D-ЗАМЕРЫ ПО {geom.get('points_count', 500)} ТОЧКАМ "
        "(ТОЛЬКО СЫРЫЕ ЦИФРЫ — ОНИ НЕ ОТРАЖАЮТ 3D-РЕЛЬЕФ КОСТЕЙ, HOODING ГЛАЗ И ВПАЛОСТЬ ЩЁК, ОЦЕНИВАЙ 3D-АНАТОМИЮ ГЛАЗАМИ):",
        f"- Поза головы: yaw {geom.get('yaw_deg', 0):+.1f}°, pitch {geom.get('pitch_deg', 0):+.1f}°",
        f"- 18-парная 2D-симметрия: {sym_val:.1f}% {sym_hint}",
    ]
    sz = geom.get("symmetry_zones") or {}
    if sz:
        lines.append(
            f"  (глаза {sz.get('eyes', 86):.0f}%, брови {sz.get('brows', 86):.0f}%, "
            f"нос/рот {sz.get('nose_mouth', 86):.0f}%, контур {sz.get('contour', 86):.0f}%)"
        )
    if geom.get("eye_aspect_ratio") is not None:
        lines.append(
            f"- Компактность разреза глаз (ширина/высота): {geom['eye_aspect_ratio']:.2f} "
            "(обычно <3.0 открытые/средние, >=3.3 узкие компактные)"
        )
    if geom.get("jaw_to_cheek") is not None:
        lines.append(f"- Ширина челюсти к скулам: {geom['jaw_to_cheek']:.3f}")
    if geom.get("upper_to_mid") is not None:
        lines.append(f"- Верхняя треть (лоб) к средней: {geom['upper_to_mid']:.3f}")

    for m in geom.get("metrics") or []:
        disp = m.get("display") or ""
        if disp:
            lines.append(f"  • {m['name']}: {disp} ({m['norm']})")

    return "\n".join(lines)


def extract_visual_geometry(text, gender="m"):
    if not text:
        return None
    specs = get_visual_prop_specs(gender)
    status_tone = {
        "идеал": ("Идеал", "green"),
        "близко к идеалу": ("Близко к идеалу", "green"),
        "в норме": ("В норме", "blue"),
        "зона роста": ("Зона роста", "amber"),
        "далеко от идеала": ("Далеко от идеала", "red"),
    }

    m_shape = re.search(r"(?im)^Форма\s+лица[:\s]+([А-Яа-яЁё\-]+)", text)
    face_shape = m_shape.group(1).strip().capitalize() if m_shape else ""

    m_sym = re.search(r"(?im)^Симметрия[:\s]+(\d{2}(?:[.,]\d+)?)\s*%", text)
    sym_pct = None
    if m_sym:
        try:
            sym_pct = round(max(70.0, min(97.0, float(m_sym.group(1).replace(",", ".")))), 1)
        except ValueError:
            sym_pct = None

    found_props = {}
    for m in re.finditer(r"(?im)^PROP\|([^|\n]+)\|([^\n]+)$", text):
        pname = m.group(1).strip().lower()
        pstat_raw = m.group(2).strip().lower()
        for k_st, (canon_st, tone) in status_tone.items():
            if k_st in pstat_raw:
                found_props[pname] = (canon_st, tone)
                break

    metrics = []
    for name, norm_label in specs:
        canon_st, tone = found_props.get(name.lower(), ("В норме", "blue"))
        metrics.append(
            {
                "name": name,
                "norm": norm_label,
                "value": None,
                "display": "",
                "status": canon_st,
                "tone": tone,
            }
        )

    if not face_shape and sym_pct is None and not found_props:
        return None

    return {
        "source": "visual",
        "points_count": 0,
        "metrics": metrics,
        "symmetry_pct": sym_pct,
        "symmetry_zones": {},
        "face_shape": face_shape,
        "bio_score": None,
        "skin_cv": None,
        "face_bbox": None,
        "pts_500_norm": None,
    }


def _get_gemini_session():
    sess = getattr(_gemini_local, "session", None)
    if sess is None:
        sess = requests.Session()
        _gemini_local.session = sess
    return sess


def _pick_gemini_candidates():
    global _key_index
    models = get_active_models()
    now = time.time()
    candidates = []
    with _key_lock:
        n_keys = len(API_KEYS)
        if n_keys == 0:
            return []
        start_idx = _key_index % n_keys
        _key_index = (_key_index + 1) % n_keys
        ordered_keys = [API_KEYS[(start_idx + i) % n_keys] for i in range(n_keys)]

        for model in models:
            if _model_blocked_until.get(model, 0) > now:
                continue
            for key in ordered_keys:
                if _key_blocked_until.get(key, 0) > now:
                    continue
                if _pair_blocked_until.get((key, model), 0) > now:
                    continue
                candidates.append((key, model))

        if not candidates:
            for model in models:
                for key in ordered_keys:
                    candidates.append((key, model))
    return candidates


def _gemini_request(parts, temperature=0.0, max_tokens=2200):
    candidates = _pick_gemini_candidates()
    if not candidates:
        return None, "Не настроены API-ключи Gemini."

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": float(temperature),
            "topP": 0.9,
            "maxOutputTokens": int(max_tokens),
        },
        "safetySettings": [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ],
    }

    last_err = "Не удалось получить ответ от ИИ."
    sess = _get_gemini_session()

    for api_key, model in candidates[: max(6, len(candidates))]:
        url = f"{GEMINI_BASE_URL}/v1beta/models/{model}:generateContent?key={api_key}"
        try:
            resp = sess.post(url, json=payload, timeout=(12, 55))
            status = resp.status_code

            if status == 429:
                with _key_lock:
                    _pair_blocked_until[(api_key, model)] = time.time() + 45
                last_err = "Лимит запросов ИИ (429), пробую резервный ключ..."
                continue

            if status in (401, 403):
                with _key_lock:
                    _key_blocked_until[api_key] = time.time() + 600
                last_err = f"Ключ отклонён (HTTP {status})."
                continue

            if status == 404:
                with _key_lock:
                    _model_blocked_until[model] = time.time() + 600
                last_err = f"Модель {model} недоступна (404)."
                continue

            if status >= 500:
                with _key_lock:
                    _pair_blocked_until[(api_key, model)] = time.time() + 20
                last_err = f"Временная ошибка сервера ИИ (HTTP {status})."
                continue

            data = resp.json()
            cands = data.get("candidates") or []
            if not cands:
                block_reason = (data.get("promptFeedback") or {}).get("blockReason")
                if block_reason:
                    return None, "Изображение отклонено фильтром безопасности. Пришли обычное портретное фото."
                last_err = "Пустой ответ от ИИ."
                continue

            cand0 = cands[0]
            parts_out = ((cand0.get("content") or {}).get("parts")) or []
            text_chunks = [p.get("text", "") for p in parts_out if isinstance(p, dict) and p.get("text")]
            full_out = "\n".join(text_chunks).strip()
            if full_out:
                return full_out, None
            last_err = f"Пустой текст ответа ({cand0.get('finishReason', 'unknown')})."
        except requests.exceptions.Timeout:
            with _key_lock:
                _pair_blocked_until[(api_key, model)] = time.time() + 15
            last_err = "Превышено время ожидания ответа ИИ."
        except Exception as exc:
            last_err = f"Ошибка соединения с ИИ: {type(exc).__name__}"

    return None, last_err


def call_gemini_vision(image_bytes, prompt, temperature=0.0, max_tokens=2200):
    b64 = base64.b64encode(image_bytes).decode("ascii")
    parts = [
        {"text": prompt},
        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
    ]
    return _gemini_request(parts, temperature=temperature, max_tokens=max_tokens)


def call_gemini_text(prompt, temperature=0.35, max_tokens=1800):
    parts = [{"text": prompt}]
    return _gemini_request(parts, temperature=temperature, max_tokens=max_tokens)


def clean_ai_text(text):
    if not text:
        return ""
    s = str(text)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = re.sub(r"(?m)^\s*" + re.escape(chr(35)) + r"{1,6}\s*", "", s)
    s = s.replace("`", "")
    s = re.sub(r"(?m)^\s*[-*]\s+", "• ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _format_full_breakdown(part2, geom=None):
    cleaned = clean_ai_text(part2)
    parts = []
    if cleaned:
        parts.append(cleaned)

    if geom and geom.get("source") == "mediapipe":
        bio_lines = [f"Биометрия ({geom.get('points_count', 500)} точек):"]
        if geom.get("face_shape"):
            bio_lines.append(f"• Форма лица: {geom['face_shape']}")
        if geom.get("upper_to_mid") is not None:
            utm = float(geom["upper_to_mid"])
            fore_desc = "высокий лоб" if utm > 1.14 else ("низкий лоб" if utm < 0.86 else "пропорциональный лоб")
            bio_lines.append(f"• Верхняя треть к средней: {utm:.2f} ({fore_desc})")
        if geom.get("jaw_to_cheek") is not None:
            bio_lines.append(f"• Челюсть к скулам: {float(geom['jaw_to_cheek']):.2f}")
        if geom.get("eye_aspect_ratio") is not None:
            bio_lines.append(f"• Компактность глаз (ширина/высота): {float(geom['eye_aspect_ratio']):.2f}")
        sym = geom.get("symmetry_pct")
        sz = geom.get("symmetry_zones") or {}
        if sym is not None:
            if sz:
                bio_lines.append(
                    f"• 3D-симметрия: {sym:.1f}% "
                    f"(глаза {sz.get('eyes', 86):.0f}%, брови {sz.get('brows', 86):.0f}%, "
                    f"нос/рот {sz.get('nose_mouth', 86):.0f}%, контур {sz.get('contour', 86):.0f}%)"
                )
            else:
                bio_lines.append(f"• 3D-симметрия: {sym:.1f}%")
        for m in (geom.get("metrics") or [])[:10]:
            disp = f" {m['display']}" if m.get("display") else ""
            bio_lines.append(f"• {m['name']}:{disp} — {m['status']} ({m['norm']})")
        parts.append("\n".join(bio_lines))

    return "\n\n".join(parts)


def _compute_realistic_potential(final_score, params, raw_pot_val, raw_pot_note, gender="m"):
    s = round(float(final_score), 1)
    if s >= 8.0:
        min_gain, max_gain, cap = 0.1, 0.4, 8.7
    elif s >= 7.0:
        min_gain, max_gain, cap = 0.2, 0.7, 8.5
    elif s >= 5.5:
        min_gain, max_gain, cap = 0.4, 1.2, 8.0
    else:
        min_gain, max_gain, cap = 0.5, 1.5, 7.3

    lo = round(min(cap, s + min_gain), 1)
    hi = round(min(cap, s + max_gain), 1)

    if raw_pot_val is not None:
        pot_score = round(max(lo, min(hi, float(raw_pot_val))), 1)
    else:
        fixable = []
        for k in ("Текстура кожи", "Тон кожи", "Тёмные круги", "Брови", "Подбородок", "Скулы"):
            if k in params and float(params[k]) < s + 0.3:
                fixable.append(max(0.0, 7.6 - float(params[k])))
        est_gain = min_gain + (sum(fixable) / max(1, len(fixable))) * 0.28 if fixable else min_gain + 0.3
        pot_score = round(max(lo, min(hi, s + est_gain)), 1)

    if pot_score < s:
        pot_score = s

    note = re.sub(r"\s+", " ", str(raw_pot_note or "")).strip(" .,:;\"'«»")[:100]
    if not note:
        factors = []
        skin_avg = sum(float(params.get(k, s)) for k in ("Текстура кожи", "Тон кожи")) * 0.5
        if skin_avg < 7.2:
            factors.append("уход за кожей")
        if float(params.get("Подбородок", s)) < 7.0 or float(params.get("Скулы", s)) < 7.0:
            factors.append("снижение % жира и отёчности")
        if float(params.get("Брови", s)) < 6.8:
            factors.append("оформление бровей")
        if float(params.get("Тёмные круги", s)) < 6.5:
            factors.append("режим сна и зона глаз")
        if len(factors) < 2:
            factors.append("стрижка под форму лица" if gender == "m" else "причёска и уход")
        note = ", ".join(factors[:3])

    return pot_score, note


def normalize_adult_scores(part1, full_text="", geom=None, gender="m"):
    g = normalize_gender(gender)
    cfg = get_gender_config(g)
    raw = clean_ai_text(part1)
    if not raw:
        return None, None, None, "", {}, "", None, ""

    raw_params = {}
    for label, patterns in cfg["param_rules"]:
        for pat in patterns:
            m = re.search(
                rf"(?im)^[\s•\-]*(?:\d+[.)]\s*)?{pat}[^0-9\n]*?(\d+(?:[.,]\d+)?)\s*(?:/\s*(?:10|8))?",
                raw,
            )
            if m:
                try:
                    val = float(m.group(1).replace(",", "."))
                    if 0.5 <= val <= 10.5:
                        raw_params[label] = max(1.0, min(SCALE_MAX, val))
                        break
                except ValueError:
                    continue

    if len(raw_params) < cfg["min_params_valid"]:
        return None, None, None, "", {}, "", None, ""

    params = {k: calibrate_single_score(v) for k, v in raw_params.items()}
    low_txt = (raw + " " + (full_text or "")).lower()

    geom_metrics_list = (geom or {}).get("metrics") or []
    geom_metrics_by_name = {m.get("name"): m for m in geom_metrics_list}
    fwhr_val = float(geom["fwhr_val"]) if (geom and geom.get("fwhr_val") is not None) else None
    ear_val = float(geom["eye_aspect_ratio"]) if (geom and geom.get("eye_aspect_ratio") is not None) else None
    sym_val = float(geom["symmetry_pct"]) if (geom and geom.get("symmetry_pct") is not None) else None

    major_failo_names = ("FWHR", "Нос к межглазному", "Кантальный тилт", "ESR (глаза к лицу)")
    major_failo_points = 0.0
    for m_name in major_failo_names:
        m_obj = geom_metrics_by_name.get(m_name)
        if not m_obj:
            continue
        st = m_obj.get("status")
        if st == "Зона роста":
            major_failo_points += 1.0
        elif st == "Далеко от идеала":
            major_failo_points += 1.5
    if sym_val is not None and sym_val < 81.0:
        major_failo_points += 1.0 if sym_val >= 77.0 else 1.5

    tilt_m = geom_metrics_by_name.get("Кантальный тилт")
    tilt_val = float(tilt_m["value"]) if (tilt_m and tilt_m.get("value") is not None) else None
    if g == "m" and "Глаза" in params:
        if ear_val is not None and ear_val < 2.55 and params["Глаза"] > 6.4:
            params["Глаза"] = round(max(5.6, params["Глаза"] - 0.5), 1)
        elif (
            tilt_val is not None
            and ear_val is not None
            and tilt_val < 4.2
            and ear_val < 3.05
            and params["Глаза"] > 6.6
        ):
            params["Глаза"] = 6.6

    nm_ic_early = geom_metrics_by_name.get("Нос к межглазному")
    if nm_ic_early and "Нос" in params:
        if nm_ic_early.get("status") == "Далеко от идеала" and params["Нос"] > 5.0:
            params["Нос"] = 5.0
        elif nm_ic_early.get("status") == "Зона роста" and params["Нос"] > 5.7:
            params["Нос"] = 5.7

    sym_penalty = 0.0
    if sym_val is not None and sym_val < 81.0:
        sym_penalty = min(0.85, (81.0 - sym_val) * 0.18)

    fwhr_prop_penalty = 0.0
    if g == "m" and fwhr_val is not None and fwhr_val < 1.78:
        fwhr_prop_penalty = min(0.35, (1.78 - fwhr_val) * 3.0)

    core_vals = [params[k] for k in ("Глаза", "Скулы", "Подбородок") if k in params]
    core_avg = sum(core_vals) / len(core_vals) if core_vals else params.get("Гармония", 5.2)

    bone_vals = [params[k] for k in ("Скулы", "Подбородок") if k in params]
    bone_avg = sum(bone_vals) / len(bone_vals) if bone_vals else core_avg

    if "Гармония" in params:
        if sym_penalty > 0.0:
            params["Гармония"] = round(max(1.0, params["Гармония"] - sym_penalty), 1)
        if g == "f" and bone_avg <= 5.3:
            harm_cap = min(core_avg + 0.25, bone_avg + 0.35)
        elif bone_avg <= 5.3:
            harm_cap = core_avg + 0.25
        else:
            harm_cap = core_avg + 0.30
        if params["Гармония"] > harm_cap:
            params["Гармония"] = round(harm_cap, 1)

    bio_score = (geom or {}).get("bio_score")
    if bio_score is not None and "Пропорции" in params:
        eff_bio = min(float(bio_score), core_avg + 0.35)
        w_bio = 0.12 if (core_avg >= 7.0 and major_failo_points == 0.0) else (0.22 if g == "m" else 0.18)
        blended_prop = params["Пропорции"] * (1.0 - w_bio) + eff_bio * w_bio
        blended_prop -= fwhr_prop_penalty + sym_penalty * 0.65
        params["Пропорции"] = round(max(1.0, min(SCALE_MAX, blended_prop)), 1)
        if core_avg >= 7.0 and major_failo_points == 0.0:
            prop_floor = round(core_avg - 0.6, 1)
            if params["Пропорции"] < prop_floor:
                params["Пропорции"] = prop_floor

    harmony_ref = params.get("Гармония", 5.2)

    if geom and "Брови" in params and "Гармония" in params:
        brow_metric = geom_metrics_by_name.get("Бровь к глазу")
        brow_sym = float((geom.get("symmetry_zones") or {}).get("brows", 86.0))
        weak_brow_words = (
            "редкие брови",
            "слабые брови",
            "высокие брови",
            "асимметричные брови",
            "невыразительные брови",
        )
        if (
            brow_metric
            and brow_metric.get("status") in ("Идеал", "Близко к идеалу")
            and brow_sym >= 83.0
            and not any(wb in low_txt for wb in weak_brow_words)
        ):
            brow_floor = round(
                max(
                    harmony_ref - 0.1,
                    (harmony_ref + params.get("Глаза", harmony_ref)) * 0.5,
                ),
                1,
            )
            if params["Брови"] < brow_floor:
                params["Брови"] = brow_floor

    if geom and "Нос" in params and "Гармония" in params:
        nm_ic = geom_metrics_by_name.get("Нос к межглазному")
        nm_mo = geom_metrics_by_name.get("Нос к ширине рта")
        bad_nose_words = (
            "кривой нос",
            "искривлен",
            "горбинк",
            "массивный нос",
            "крупный нос",
            "широкий нос",
            "асимметричный нос",
            "тяжёлый кончик",
            "тяжелый кончик",
            "мягкий кончик",
            "округлый кончик",
            "утолщ",
            "длинный нос",
            "крупный кончик",
        )
        if (
            nm_ic
            and nm_mo
            and nm_ic.get("status") in ("Идеал", "Близко к идеалу", "В норме")
            and nm_mo.get("status") in ("Идеал", "Близко к идеалу", "В норме")
            and not any(bw in low_txt for bw in bad_nose_words)
        ):
            nose_cap = 7.4 if core_avg >= 7.0 else 7.0
            nose_floor = round(min(nose_cap, max(5.0, harmony_ref - 0.7)), 1)
            if params["Нос"] < nose_floor:
                params["Нос"] = nose_floor

    if geom and "Губы" in params and "Гармония" in params:
        lip_m = geom_metrics_by_name.get("Полнота губ")
        bad_lip_words = (
            "тонкие губы",
            "узкие губы",
            "асимметричные губы",
            "несбалансированные губы",
        )
        if (
            lip_m
            and lip_m.get("status") in ("Идеал", "Близко к идеалу")
            and not any(bw in low_txt for bw in bad_lip_words)
        ):
            lip_cap = 7.4 if core_avg >= 7.0 else 7.0
            lip_floor = round(min(lip_cap, max(5.0, harmony_ref - 0.7)), 1)
            if params["Губы"] < lip_floor:
                params["Губы"] = lip_floor

    skin_defect_words = (
        "акне",
        "прыщ",
        "высыпан",
        "воспален",
        "постакне",
        "пост-акне",
        "рубец",
        "рубц",
        "шрам",
        "угр",
        "комедон",
        "чёрные точк",
        "черные точк",
        "расширенные пор",
        "порист",
        "бугрист",
        "шелуш",
        "жирный блеск",
        "жирност",
        "покраснен",
        "купероз",
        "пигментац",
        "пятнист",
        "раздражен",
        "сып",
    )
    has_skin_defects = any(sw in low_txt for sw in skin_defect_words)

    if not has_skin_defects:
        if g == "f":
            clean_skin_floor = round(min(6.9, max(5.7, harmony_ref)), 1)
        else:
            clean_skin_floor = round(min(7.4, max(6.0, harmony_ref)), 1)
        if "Текстура кожи" in params and params["Текстура кожи"] < clean_skin_floor:
            params["Текстура кожи"] = clean_skin_floor
        if "Тон кожи" in params and params["Тон кожи"] < clean_skin_floor:
            params["Тон кожи"] = clean_skin_floor

    if "Тон кожи" in params and "Текстура кожи" in params:
        tone_ceiling = min(8.4, params["Текстура кожи"] + 1.0)
        if params["Тон кожи"] > tone_ceiling:
            params["Тон кожи"] = round(tone_ceiling, 1)

    severe_circles_words = (
        "выраженные тёмные круги",
        "выраженные темные круги",
        "глубокие тёмные круги",
        "глубокие темные круги",
        "сильные мешки",
        "выраженные мешки",
        "сильная пигментация под глазами",
        "резкие синяки",
        "сильные синяки",
    )
    has_severe_circles = any(sw in low_txt for sw in severe_circles_words)

    if "Тёмные круги" in params and "Гармония" in params:
        if not has_severe_circles and params["Тёмные круги"] < harmony_ref:
            params["Тёмные круги"] = harmony_ref

    if g == "m" and "Растительность" in params and "Гармония" in params:
        messy_words = ("неряшлив", "неухож", "клочк", "неравномерн", "редкая бород", "редкая щетин")
        if not any(mw in low_txt for mw in messy_words):
            params["Растительность"] = params["Гармония"]

    weights = cfg["param_weights"]
    present_w_sum = sum(params[k] * weights.get(k, 0.05) for k in params)
    present_w_tot = sum(weights.get(k, 0.05) for k in params)
    fallback_avg = round(present_w_sum / max(1e-6, present_w_tot), 1)
    for label, _ in cfg["param_rules"]:
        if label not in params:
            params[label] = fallback_avg

    w_sum = sum(params[k] * weights.get(k, 0.05) for k in params)
    w_tot = sum(weights.get(k, 0.05) for k in params)
    score_all = w_sum / max(1e-6, w_tot)

    if not has_severe_circles and "Тёмные круги" in params:
        w_sum_nc = sum(params[k] * weights.get(k, 0.05) for k in params if k != "Тёмные круги")
        w_tot_nc = sum(weights.get(k, 0.05) for k in params if k != "Тёмные круги")
        score_nc = w_sum_nc / max(1e-6, w_tot_nc)
        final_raw = max(score_all, score_nc)
    else:
        final_raw = score_all

    if bone_avg <= 5.3:
        if g == "f":
            final_raw = min(final_raw, core_avg + 0.3, bone_avg + 0.4)
        else:
            final_raw = min(final_raw, core_avg + 0.3)
    elif final_raw > core_avg + 0.30:
        final_raw = core_avg + 0.30

    if sym_penalty > 0.0:
        final_raw = max(1.0, final_raw - sym_penalty * 0.45)

    if g == "m":
        if major_failo_points >= 2.0 and final_raw > 6.1:
            final_raw = min(6.4, 6.1 + (final_raw - 6.1) * 0.35)
        elif major_failo_points >= 1.0 and final_raw > 6.3:
            final_raw = min(6.6, 6.3 + (final_raw - 6.3) * 0.45)

    if final_raw > 8.5:
        final_raw = 8.5 + (final_raw - 8.5) * 0.35

    final_score = round(max(1.0, min(9.2, final_raw)), 1)
    category = category_by_score(final_score, gender=g)

    m_arch = re.search(r"(?im)^Архетип[:\s]+(.+)$", raw)
    archetype = normalize_archetype(m_arch.group(1) if m_arch else "", gender=g, score=final_score)

    m_pot = re.search(r"(?im)^Потенциал[:\s]+(\d+(?:[.,]\d+)?)\s*(?:/\s*10)?", raw)
    raw_pot_val = None
    if m_pot:
        try:
            raw_pot_val = float(m_pot.group(1).replace(",", "."))
        except ValueError:
            raw_pot_val = None

    m_pnote = re.search(r"(?im)^Факторы\s+роста[:\s]+(.+)$", raw)
    raw_pot_note = m_pnote.group(1).strip() if m_pnote else ""

    potential_score, potential_note = _compute_realistic_potential(
        final_score, params, raw_pot_val, raw_pot_note, gender=g
    )

    m_verd = re.search(r"(?im)^Вердикт[:\s]+(.+)$", raw)
    verdict = m_verd.group(1).strip() if m_verd else ""
    verdict = re.sub(r"\s+", " ", verdict).strip(" \"'«»")[:160]

    pot_diff = round(potential_score - final_score, 1)
    lines = [f"{label}: {params[label]:.1f}/10" for label, _ in cfg["param_rules"]]
    lines.append("")
    lines.append(f"Итоговая оценка: {final_score:.1f}/10")
    lines.append(f"Категория: {category}")
    lines.append(f"Архетип: {archetype}")
    lines.append(f"Потенциал: {potential_score:.1f}/10 (+{pot_diff:.1f})")
    if potential_note:
        lines.append(f"Факторы роста: {potential_note}")
    if verdict:
        lines.append(f"Вердикт: {verdict}")

    return "\n".join(lines), final_score, category, verdict, params, archetype, potential_score, potential_note


def normalize_profile_scores(part1, gender="m"):
    g = normalize_gender(gender)
    cfg = get_gender_config(g)
    raw = clean_ai_text(part1)
    if not raw:
        return None, None, None, "", {}

    params = {}
    w_sum = 0.0
    w_tot = 0.0
    for label, pattern, weight in cfg["profile_param_rules"]:
        m = re.search(
            rf"(?im)^[\s•\-]*(?:\d+[.)]\s*)?{pattern}[^0-9\n]*?(\d+(?:[.,]\d+)?)\s*(?:/\s*(?:10|8))?",
            raw,
        )
        if m:
            try:
                val = calibrate_single_score(float(m.group(1).replace(",", ".")))
                params[label] = val
                w_sum += val * weight
                w_tot += weight
            except ValueError:
                continue

    if len(params) < 4:
        return None, None, None, "", {}

    final_raw = w_sum / max(1e-6, w_tot)
    if final_raw > 8.5:
        final_raw = 8.5 + (final_raw - 8.5) * 0.35
    final_score = round(max(1.0, min(9.2, final_raw)), 1)
    for label, _, _ in cfg["profile_param_rules"]:
        if label not in params:
            params[label] = final_score

    category = category_by_score(final_score, gender=g)
    m_verd = re.search(r"(?im)^Вердикт[:\s]+(.+)$", raw)
    verdict = m_verd.group(1).strip() if m_verd else ""
    verdict = re.sub(r"\s+", " ", verdict).strip(" \"'«»")[:160]

    lines = [f"{label}: {params[label]:.1f}/10" for label, _, _ in cfg["profile_param_rules"]]
    lines.append("")
    lines.append(f"Итоговая оценка: {final_score:.1f}/10")
    lines.append(f"Категория: {category}")
    if verdict:
        lines.append(f"Вердикт: {verdict}")

    return "\n".join(lines), final_score, category, verdict, params


def _calc_psl_percentile(score):
    z = (float(score) - 5.15) / 1.05
    pct = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100.0
    return max(1, min(99, int(round(pct))))


def _score_color(val):
    v = float(val)
    if v >= 7.0:
        return (52, 211, 153, 255)
    if v >= 5.0:
        return (76, 141, 255, 255)
    if v >= 3.8:
        return (245, 158, 11, 255)
    return (244, 63, 94, 255)


def _tone_palette(tone):
    if tone == "green":
        return (16, 54, 42, 255), (27, 94, 68, 255), (52, 211, 153, 255)
    if tone == "amber":
        return (58, 42, 16, 255), (120, 82, 24, 255), (251, 191, 36, 255)
    if tone == "red":
        return (64, 22, 34, 255), (128, 38, 56, 255), (251, 113, 133, 255)
    if tone == "purple":
        return (40, 26, 68, 255), (104, 68, 174, 255), (216, 180, 254, 255)
    return (20, 41, 74, 255), (38, 79, 138, 255), (96, 165, 250, 255)


def _pill_card(draw, x, y, w, h, text, font, bg, border, fg, base_size=None, bold=True):
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=bg, outline=border, width=1)
    use_font = font
    if draw.textlength(text, font=use_font) > (w - 14):
        start_sz = int(base_size) if base_size else max(10, int(getattr(font, "size", 12)))
        use_font = _fit_font(draw, text, max(20, w - 14), start_sz, min_size=8, bold=bold)
    bb = draw.textbbox((0, 0), text, font=use_font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((x + (w - tw) / 2.0, y + (h - th) / 2.0 - bb[1]), text, font=use_font, fill=fg)


def _draw_ring_card(draw, cx, cy, radius, ratio, center_txt, label_txt, accent):
    ratio = max(0.0, min(1.0, float(ratio)))
    bbox = (cx - radius, cy - radius, cx + radius, cy + radius)
    draw.arc(bbox, start=0, end=360, fill=(30, 38, 56, 255), width=6)
    if ratio > 0.01:
        draw.arc(bbox, start=-90, end=-90 + int(360 * ratio), fill=accent, width=6)

    f_val = get_font(18 if len(center_txt) <= 4 else 15, bold=True)
    vb = draw.textbbox((0, 0), center_txt, font=f_val)
    vw, vh = vb[2] - vb[0], vb[3] - vb[1]
    draw.text((cx - vw / 2.0, cy - vh / 2.0 - vb[1]), center_txt, font=f_val, fill=(248, 250, 252, 255))

    f_lbl = _fit_font(draw, label_txt, 134, 12, min_size=9, bold=False)
    lb = draw.textbbox((0, 0), label_txt, font=f_lbl)
    lw = lb[2] - lb[0]
    draw.text((cx - lw / 2.0, cy + radius + 10), label_txt, font=f_lbl, fill=(148, 163, 184, 255))


def _draw_radar_card(base_img, cx, cy, radius, labels, values):
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    n = len(labels)
    if n < 3:
        return base_img

    for frac in (0.25, 0.50, 0.75, 1.0):
        ring_pts = [
            (
                cx + radius * frac * math.cos(-math.pi / 2 + 2 * math.pi * i / n),
                cy + radius * frac * math.sin(-math.pi / 2 + 2 * math.pi * i / n),
            )
            for i in range(n)
        ]
        odraw.polygon(ring_pts, outline=(38, 47, 68, 210))

    f_lbl = get_font(12, bold=False)
    poly_pts = []
    for i, label in enumerate(labels):
        ang = -math.pi / 2 + 2 * math.pi * i / n
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        odraw.line((cx, cy, cx + radius * cos_a, cy + radius * sin_a), fill=(38, 47, 68, 190), width=1)

        frac = max(0.14, min(1.0, float(values[i]) / SCALE_MAX))
        poly_pts.append((cx + radius * frac * cos_a, cy + radius * frac * sin_a))

        bb = odraw.textbbox((0, 0), label, font=f_lbl)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        lx = cx + (radius + 16) * cos_a
        ly = cy + (radius + 16) * sin_a
        if cos_a < -0.25:
            tx = lx - lw
        elif cos_a > 0.25:
            tx = lx
        else:
            tx = lx - lw / 2.0
        ty = ly - lh / 2.0 - bb[1]
        odraw.text((tx, ty), label, font=f_lbl, fill=(148, 163, 184, 255))

    odraw.polygon(poly_pts, fill=(76, 141, 255, 76), outline=(96, 165, 250, 245))
    for px, py in poly_pts:
        odraw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(219, 234, 254, 255))

    return Image.alpha_composite(base_img, overlay)


_MESH_CONTOUR_CHAINS = [
    [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
     148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33],
    [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249, 263],
    [70, 63, 105, 66, 107],
    [300, 293, 334, 296, 336],
    [9, 168, 6, 197, 195, 5, 4, 1, 19],
    [64, 98, 97, 2, 326, 327, 294],
    [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61],
    [234, 116, 117, 118, 119, 120, 47, 195, 277, 349, 348, 347, 346, 345, 454],
]

_KEY_LANDMARK_DOTS = [
    10, 151, 9, 168, 1, 2, 0, 17, 152,
    33, 133, 159, 145, 263, 362, 386, 374,
    70, 105, 107, 300, 334, 336,
    64, 294, 61, 291, 234, 454, 172, 397,
]


def crop_portrait_with_mesh(image_bytes, size, geom=None):
    with io.BytesIO(image_bytes) as bio, Image.open(bio) as src:
        img = src.convert("RGBA")
        w, h = img.size

        face_bbox = (geom or {}).get("face_bbox")
        if face_bbox:
            x0, y0, x1, y1 = face_bbox
            fcx = (x0 + x1) * 0.5 * w
            fcy = (y0 + y1) * 0.49 * h
            fw = (x1 - x0) * w
            fh = (y1 - y0) * h
            side = min(w, h, max(fw * 1.92, fh * 1.65, min(w, h) * 0.48))
        else:
            side = float(min(w, h))
            fcx, fcy = w * 0.5, h * 0.45

        left = max(0.0, min(w - side, fcx - side * 0.5))
        top = max(0.0, min(h - side, fcy - side * 0.48))
        crop_box = (int(left), int(top), int(left + side), int(top + side))
        cropped = img.crop(crop_box).resize((size, size), Image.Resampling.LANCZOS)

        pts_500 = (geom or {}).get("pts_500_norm")
        if pts_500 and len(pts_500) >= 468:
            mesh_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            mdraw = ImageDraw.Draw(mesh_layer)

            def to_crop(pt_n):
                px = (pt_n[0] * w - left) / max(1.0, side) * size
                py = (pt_n[1] * h - top) / max(1.0, side) * size
                return px, py

            mapped = [to_crop(p) for p in pts_500]

            for chain in _MESH_CONTOUR_CHAINS:
                poly = [mapped[i] for i in chain if i < len(mapped)]
                if len(poly) >= 2:
                    mdraw.line(poly, fill=(210, 225, 255, 108), width=1)

            for idx in range(0, len(mapped), 3):
                mx, my = mapped[idx]
                if 2 <= mx <= size - 2 and 2 <= my <= size - 2:
                    mdraw.ellipse((mx - 1, my - 1, mx + 1, my + 1), fill=(226, 236, 255, 115))

            for idx in _KEY_LANDMARK_DOTS:
                if idx < len(mapped):
                    mx, my = mapped[idx]
                    if 3 <= mx <= size - 3 and 3 <= my <= size - 3:
                        mdraw.ellipse((mx - 2.3, my - 2.3, mx + 2.3, my + 2.3), fill=(255, 255, 255, 220))

            cropped = Image.alpha_composite(cropped, mesh_layer)

        mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, size, size), radius=16, fill=255)
        out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        out.paste(cropped, (0, 0), mask)
        return out


def render_result_card(
    image_bytes,
    scores_text,
    geom=None,
    gender="m",
    bot_username=None,
    params=None,
    final_score=None,
    category=None,
    verdict=None,
    archetype="",
    potential_score=None,
):
    g = normalize_gender(gender)
    cfg = get_gender_config(g)

    if params is None or final_score is None:
        fb = extract_metrics_fallback(scores_text, gender=g) or {}
        params = params or fb.get("params") or {}
        final_score = final_score if final_score is not None else float(fb.get("final_score") or 5.0)
        category = category or fb.get("category") or category_by_score(final_score, gender=g)
        verdict = verdict if verdict is not None else fb.get("verdict", "")
        archetype = archetype or fb.get("archetype", "")
        if potential_score is None:
            potential_score = fb.get("potential_score")
    else:
        category = category or category_by_score(final_score, gender=g)
        verdict = verdict or ""

    BG = (11, 14, 21, 255)
    CARD = (18, 22, 32, 255)
    BORDER = (34, 41, 58, 255)
    WHITE = (248, 250, 252, 255)
    MUTED = (138, 150, 172, 255)

    W, H = 900, 1140
    canvas = Image.new("RGBA", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    f_brand = get_font(22, bold=True)
    brand_txt = "ADONIS PSL"
    draw.text((28, 22), brand_txt, font=f_brand, fill=WHITE)
    brand_w = int(draw.textlength(brand_txt, font=f_brand))

    b_bg = (42, 24, 54, 255) if g == "f" else (20, 41, 74, 255)
    b_bd = (116, 58, 152, 255) if g == "f" else (38, 79, 138, 255)
    b_fg = (216, 180, 254, 255) if g == "f" else (96, 165, 250, 255)
    f_badge = get_font(11, bold=True)
    badge_w = max(148, int(draw.textlength(cfg["badge"], font=f_badge)) + 28)
    _pill_card(draw, 28 + brand_w + 18, 22, badge_w, 28, cfg["badge"], f_badge, b_bg, b_bd, b_fg, base_size=11, bold=True)

    wm = f"@{bot_username}" if bot_username else "ADONIS PSL"
    f_wm = get_font(14, bold=False)
    wm_w = draw.textlength(wm, font=f_wm)
    draw.text((W - 28 - wm_w, 26), wm, font=f_wm, fill=MUTED)

    draw.rounded_rectangle((28, 68, 344, 388), radius=20, fill=CARD, outline=BORDER, width=1)
    portrait = crop_portrait_with_mesh(image_bytes, 292, geom=geom)
    canvas.alpha_composite(portrait, (40, 82))
    draw = ImageDraw.Draw(canvas)

    face_shape = (geom or {}).get("face_shape") or ""
    if face_shape:
        f_sh = _fit_font(draw, face_shape, 210, 13, min_size=10, bold=True)
        sw = min(236, int(draw.textlength(face_shape, font=f_sh)) + 26)
        draw.rounded_rectangle(
            (52, 336, 52 + sw, 364),
            radius=14,
            fill=(10, 14, 22, 225),
            outline=(56, 70, 96, 220),
            width=1,
        )
        sb = draw.textbbox((0, 0), face_shape, font=f_sh)
        stw, sth = sb[2] - sb[0], sb[3] - sb[1]
        draw.text((52 + (sw - stw) / 2.0, 336 + (28 - sth) / 2.0 - sb[1]), face_shape, font=f_sh, fill=WHITE)

    draw.rounded_rectangle((364, 68, 872, 388), radius=20, fill=CARD, outline=BORDER, width=1)
    draw.text((390, 82), "ОБЩАЯ ОЦЕНКА", font=get_font(11, bold=True), fill=MUTED)

    f_big = get_font(52, bold=True)
    f_sl = get_font(23, bold=False)
    sc_str = f"{float(final_score):.1f}"
    draw.text((390, 96), sc_str, font=f_big, fill=WHITE)
    sc_w = draw.textlength(sc_str, font=f_big)
    sl_w = draw.textlength("/10", font=f_sl)
    draw.text((390 + sc_w + 4, 122), "/10", font=f_sl, fill=(100, 116, 139, 255))

    cat_x = int(390 + sc_w + sl_w + 20)
    max_cat_w = max(130, 852 - cat_x)
    cat_up = category.upper()
    f_cat = _fit_font(draw, cat_up, max_cat_w - 22, 13, min_size=9, bold=True)
    cat_w = min(max_cat_w, max(112, int(draw.textlength(cat_up, font=f_cat)) + 26))
    cat_tone = "green" if float(final_score) >= 7.0 else "blue"
    c_bg, c_bd, c_fg = _tone_palette(cat_tone)
    _pill_card(draw, cat_x, 100, cat_w, 28, cat_up, f_cat, c_bg, c_bd, c_fg, base_size=13, bold=True)

    if archetype:
        arch_txt = f"ТИПАЖ: {archetype.upper()}"
        f_arch = _fit_font(draw, arch_txt, max_cat_w - 20, 11, min_size=8, bold=True)
        arch_w = min(max_cat_w, max(112, int(draw.textlength(arch_txt, font=f_arch)) + 22))
        a_bg, a_bd, a_fg = _tone_palette("purple")
        _pill_card(draw, cat_x, 133, arch_w, 24, arch_txt, f_arch, a_bg, a_bd, a_fg, base_size=11, bold=True)

    pct = _calc_psl_percentile(final_score)
    pct_txt = f"Выше, чем у {pct} из 100"
    f_pct = get_font(14, bold=True)
    draw.text((390, 165), pct_txt, font=f_pct, fill=(96, 165, 250, 255))

    if potential_score is not None and float(potential_score) > float(final_score) + 0.05:
        pot_val = float(potential_score)
        pot_diff = round(pot_val - float(final_score), 1)
        pot_txt = f"Потенциал: {pot_val:.1f}/10 (+{pot_diff:.1f})"
        avail_pot_w = max(120, 852 - int(390 + draw.textlength(pct_txt, font=f_pct) + 14))
        f_pot = _fit_font(draw, pot_txt, avail_pot_w, 13, min_size=10, bold=True)
        pot_w = draw.textlength(pot_txt, font=f_pot)
        draw.text((852 - pot_w, 166), pot_txt, font=f_pot, fill=(52, 211, 153, 255))

    v_raw = verdict or "Биометрический анализ пропорций и анатомии лица."
    fv = get_font(12, bold=False)
    v_lines = _wrap_card_text(draw, v_raw, fv, 460, max_lines=2)
    for i, line in enumerate(v_lines):
        draw.text((390, 192 + i * 17), line, font=fv, fill=(203, 213, 225, 255))

    sym_pct = (geom or {}).get("symmetry_pct")
    skin_vals = [float(params[k]) for k in ("Текстура кожи", "Тон кожи", "Тёмные круги") if k in params]
    skin_avg = sum(skin_vals) / len(skin_vals) if skin_vals else float(final_score)
    harmony_val = float(params.get("Гармония", final_score))

    if sym_pct is not None:
        r1_txt, r1_rat, r1_lbl = f"{sym_pct:.0f}%", sym_pct / 100.0, "Симметрия"
    else:
        pv = float(params.get("Пропорции", final_score))
        r1_txt, r1_rat, r1_lbl = f"{pv:.1f}", pv / SCALE_MAX, "Пропорции"

    _draw_ring_card(draw, 464, 308, 36, r1_rat, r1_txt, r1_lbl, (76, 141, 255, 255))
    _draw_ring_card(draw, 618, 308, 36, skin_avg / SCALE_MAX, f"{skin_avg:.1f}", "Состояние кожи", (56, 189, 248, 255))
    _draw_ring_card(draw, 772, 308, 36, harmony_val / SCALE_MAX, f"{harmony_val:.1f}", "Гармония черт", (129, 140, 248, 255))

    draw.rounded_rectangle((28, 408, 434, 1084), radius=20, fill=CARD, outline=BORDER, width=1)
    draw.text((50, 428), "ОЦЕНКИ ПО ЧЕРТАМ", font=get_font(12, bold=True), fill=MUTED)

    ordered_keys = cfg["ordered_card_keys"]
    row_step = 47 if len(ordered_keys) >= 13 else 50
    ry = 462
    f_num = get_font(15, bold=True)
    f_sym_num = get_font(14, bold=True)
    for key in ordered_keys:
        if key == "__SYMMETRY__":
            f_lbl = _fit_font(draw, "Симметрия", 142, 14, min_size=11, bold=False)
            draw.text((50, ry + 2), "Симметрия", font=f_lbl, fill=(226, 232, 240, 255))
            if sym_pct is not None:
                s_col = (52, 211, 153, 255) if sym_pct >= 89.0 else ((76, 141, 255, 255) if sym_pct >= 83.0 else (245, 158, 11, 255))
                draw.text((196, ry + 3), f"{sym_pct:.1f}%", font=f_sym_num, fill=s_col)
                s_lbl, s_tone = (
                    ("Идеал", "green")
                    if sym_pct >= 93.0
                    else (("Высокая", "green") if sym_pct >= 89.0 else (("В норме", "blue") if sym_pct >= 83.0 else ("Зона роста", "amber")))
                )
                pb, pbd, pfg = _tone_palette(s_tone)
                _pill_card(draw, 260, ry, 148, 24, s_lbl, get_font(11, bold=True), pb, pbd, pfg, base_size=11, bold=True)
            else:
                draw.text((204, ry + 2), "—", font=f_num, fill=MUTED)
        else:
            val = float(params.get(key, final_score))
            f_lbl = _fit_font(draw, key, 148, 14, min_size=10, bold=False)
            draw.text((50, ry + 2), key, font=f_lbl, fill=(226, 232, 240, 255))
            col = _score_color(val)
            draw.text((204, ry + 2), f"{val:.1f}", font=f_num, fill=col)

            bx0, bx1 = 260, 408
            draw.rounded_rectangle((bx0, ry + 7, bx1, ry + 17), radius=5, fill=(28, 35, 51, 255))
            fw = max(10, int((bx1 - bx0) * max(0.0, min(1.0, val / SCALE_MAX))))
            draw.rounded_rectangle((bx0, ry + 7, bx0 + fw, ry + 17), radius=5, fill=col)
        ry += row_step

    draw.rounded_rectangle((452, 408, 872, 824), radius=20, fill=CARD, outline=BORDER, width=1)
    is_mp = (geom or {}).get("source") == "mediapipe"
    prop_title = f"ПРОПОРЦИИ ({geom.get('points_count', 500)} ТОЧЕК)" if is_mp else "ПРОПОРЦИИ ЛИЦА"
    draw.text((472, 426), prop_title, font=get_font(12, bold=True), fill=MUTED)

    g_metrics = (geom or {}).get("metrics") or []
    if not g_metrics:
        g_metrics = [
            {"name": n, "norm": nl, "display": "", "status": "В норме", "tone": "blue"}
            for n, nl in get_visual_prop_specs(g)
        ]

    f_pval = get_font(13, bold=True)
    f_pst = get_font(11, bold=True)
    py = 458
    for m in g_metrics[:10]:
        name_txt = m["name"]
        norm_txt = m.get("norm", "")
        f_pn_fit = _fit_font(draw, name_txt, 178, 13, min_size=10, bold=True)
        draw.text((472, py), name_txt, font=f_pn_fit, fill=(226, 232, 240, 255))
        f_pnorm_fit = _fit_font(draw, norm_txt, 178, 10, min_size=8, bold=False)
        draw.text((472, py + 15), norm_txt, font=f_pnorm_fit, fill=(100, 116, 139, 255))

        disp = m.get("display") or ""
        if disp:
            dw = draw.textlength(disp, font=f_pval)
            draw.text((714 - dw, py + 5), disp, font=f_pval, fill=WHITE)

        pb, pbd, pfg = _tone_palette(m.get("tone", "blue"))
        _pill_card(draw, 722, py + 2, 134, 24, m.get("status", "В норме"), f_pst, pb, pbd, pfg, base_size=11, bold=True)
        py += 36

    draw.rounded_rectangle((452, 842, 872, 1084), radius=20, fill=CARD, outline=BORDER, width=1)
    draw.text((472, 858), "РАДАР ЧЕРТ", font=get_font(12, bold=True), fill=MUTED)

    radar_labels = ["Глаза", "Скулы", "Челюсть", "Нос", "Пропорции", "Кожа", "Брови"]
    radar_vals = [
        float(params.get("Глаза", final_score)),
        float(params.get("Скулы", final_score)),
        float(params.get("Подбородок", final_score)),
        float(params.get("Нос", final_score)),
        float(params.get("Пропорции", final_score)),
        skin_avg,
        float(params.get("Брови", final_score)),
    ]
    canvas = _draw_radar_card(canvas, 662, 974, 66, radar_labels, radar_vals)
    draw = ImageDraw.Draw(canvas)

    footer = f"ADONIS PSL • BIOMETRIC FACE ANALYSIS • {wm}"
    f_ft = get_font(12, bold=False)
    fw_t = draw.textlength(footer, font=f_ft)
    draw.text(((W - fw_t) / 2.0, 1104), footer, font=f_ft, fill=(100, 116, 139, 255))

    with io.BytesIO() as out_buf:
        canvas.convert("RGB").save(out_buf, format="JPEG", quality=92, subsampling=0)
        return out_buf.getvalue()


def render_profile_card(
    image_bytes,
    scores_text,
    gender="m",
    bot_username=None,
    params=None,
    final_score=None,
    category=None,
    verdict=None,
):
    g = normalize_gender(gender)
    cfg = get_gender_config(g)
    params = params or {}
    final_score = float(final_score) if final_score is not None else 5.0
    category = category or category_by_score(final_score, gender=g)
    verdict = verdict or "Структурная оценка бокового профиля лица."

    BG = (11, 14, 21, 255)
    CARD = (18, 22, 32, 255)
    BORDER = (34, 41, 58, 255)
    WHITE = (248, 250, 252, 255)
    MUTED = (138, 150, 172, 255)

    W, H = 900, 560
    canvas = Image.new("RGBA", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    f_brand = get_font(22, bold=True)
    brand_txt = "ADONIS PSL"
    draw.text((28, 22), brand_txt, font=f_brand, fill=WHITE)
    brand_w = int(draw.textlength(brand_txt, font=f_brand))

    b_bg = (42, 24, 54, 255) if g == "f" else (20, 41, 74, 255)
    b_bd = (116, 58, 152, 255) if g == "f" else (38, 79, 138, 255)
    b_fg = (216, 180, 254, 255) if g == "f" else (96, 165, 250, 255)
    f_badge = get_font(11, bold=True)
    badge_w = max(168, int(draw.textlength(cfg["profile_badge"], font=f_badge)) + 28)
    _pill_card(draw, 28 + brand_w + 18, 22, badge_w, 28, cfg["profile_badge"], f_badge, b_bg, b_bd, b_fg, base_size=11, bold=True)

    wm = f"@{bot_username}" if bot_username else "ADONIS PSL"
    f_wm = get_font(14, bold=False)
    draw.text((W - 28 - draw.textlength(wm, font=f_wm), 26), wm, font=f_wm, fill=MUTED)

    draw.rounded_rectangle((28, 68, 344, 504), radius=20, fill=CARD, outline=BORDER, width=1)
    with io.BytesIO(image_bytes) as bio, Image.open(bio) as src:
        im = src.convert("RGBA")
        iw, ih = im.size
        tw, th = 292, 412
        tr = tw / float(th)
        if iw / float(ih) > tr:
            ch = ih
            cw = ch * tr
        else:
            cw = iw
            ch = cw / tr
        left = (iw - cw) * 0.5
        top = (ih - ch) * 0.44
        cropped = im.crop((int(left), int(top), int(left + cw), int(top + ch))).resize((tw, th), Image.Resampling.LANCZOS)
        mask = Image.new("L", (tw, th), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw, th), radius=16, fill=255)
        port = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        port.paste(cropped, (0, 0), mask)
    canvas.alpha_composite(port, (40, 80))
    draw = ImageDraw.Draw(canvas)

    draw.rounded_rectangle((364, 68, 872, 504), radius=20, fill=CARD, outline=BORDER, width=1)
    draw.text((390, 90), "ОЦЕНКА БОКОВОГО ПРОФИЛЯ", font=get_font(12, bold=True), fill=MUTED)

    f_big = get_font(52, bold=True)
    f_sl = get_font(23, bold=False)
    sc_str = f"{final_score:.1f}"
    draw.text((390, 108), sc_str, font=f_big, fill=WHITE)
    sc_w = draw.textlength(sc_str, font=f_big)
    sl_w = draw.textlength("/10", font=f_sl)
    draw.text((390 + sc_w + 4, 134), "/10", font=f_sl, fill=(100, 116, 139, 255))

    cat_x = int(390 + sc_w + sl_w + 20)
    max_cat_w = max(120, 850 - cat_x)
    cat_up = category.upper()
    f_cat = _fit_font(draw, cat_up, max_cat_w - 24, 14, min_size=10, bold=True)
    cat_w = min(max_cat_w, max(116, int(draw.textlength(cat_up, font=f_cat)) + 30))
    c_bg, c_bd, c_fg = _tone_palette("green" if final_score >= 7.0 else "blue")
    _pill_card(draw, cat_x, 124, cat_w, 32, cat_up, f_cat, c_bg, c_bd, c_fg, base_size=14, bold=True)

    fv = get_font(13, bold=False)
    for i, line in enumerate(_wrap_card_text(draw, verdict, fv, 456, max_lines=2)):
        draw.text((390, 174 + i * 19), line, font=fv, fill=(203, 213, 225, 255))

    py = 232
    f_num = get_font(15, bold=True)
    for label, _, _ in cfg["profile_param_rules"]:
        val = float(params.get(label, final_score))
        f_lbl = _fit_font(draw, label, 224, 14, min_size=11, bold=False)
        draw.text((390, py), label, font=f_lbl, fill=(226, 232, 240, 255))
        col = _score_color(val)
        draw.text((628, py), f"{val:.1f}", font=f_num, fill=col)

        bx0, bx1 = 684, 846
        draw.rounded_rectangle((bx0, py + 6, bx1, py + 16), radius=5, fill=(28, 35, 51, 255))
        fw = max(10, int((bx1 - bx0) * max(0.0, min(1.0, val / SCALE_MAX))))
        draw.rounded_rectangle((bx0, py + 6, bx0 + fw, py + 16), radius=5, fill=col)
        py += 44

    footer = f"ADONIS PSL • SIDE PROFILE ANALYSIS • {wm}"
    f_ft = get_font(12, bold=False)
    draw.text(((W - draw.textlength(footer, font=f_ft)) / 2.0, 524), footer, font=f_ft, fill=(100, 116, 139, 255))

    with io.BytesIO() as out_buf:
        canvas.convert("RGB").save(out_buf, format="JPEG", quality=92, subsampling=0)
        return out_buf.getvalue()
# ... existing code ...
        except Exception as e:
            err_low = str(e).lower()
            if any(tok in err_low for tok in not_member_errors):
                api_missing.append(ch)
            else:
                log_error(f"check_sub({user_id}, {ch['chat_id']}): {e}")
                unverified_all_ids.append(ch_id_str)
                if ch_id_str not in confirmed_ids:
                    unverified_missing.append(ch)

    all_missing = api_missing + unverified_missing
    return len(all_missing) == 0, api_missing, unverified_missing, unverified_all_ids


def build_op_gate_screen(missing_channels=None, user_id=None):
    channels = missing_channels if missing_channels else get_required_bonus_channels()
    valid_channels = [ch for ch in channels if is_valid_button_url(ch.get("url"))]
    kb = InlineKeyboardMarkup(row_width=1)
    for ch in valid_channels:
        btn_lbl = f"📢 {ch['title']}" if len(valid_channels) > 1 else f"📢 Подписаться: {ch['title']}"
        kb.add(InlineKeyboardButton(btn_lbl[:60], url=ch["url"]))
    kb.add(InlineKeyboardButton("✅ Я подписался — проверить", callback_data="op:check"))

    if len(valid_channels) == 1:
        ch_part = f"Подпишись на канал <b>{html.escape(valid_channels[0]['title'])}</b> по кнопке ниже."
    elif valid_channels:
        ch_list = "\n".join(f"• <b>{html.escape(ch['title'])}</b>" for ch in valid_channels)
        ch_part = f"Подпишись на каналы ({len(valid_channels)} шт.):\n{ch_list}"
    else:
        ch_part = "Подпишись на обязательные каналы и нажми кнопку проверки ниже."

    reward_line = ""
    if user_id is not None and is_op_reward_available_for_user(user_id):
        rew_lbl = format_op_reward_label()
        reward_line = f"\n\n🎁 <b>Бонус за подписку на все каналы:</b> <b>{html.escape(rew_lbl)}</b>!"

    text = (
        "<b>🔒 Обязательная подписка для анализа</b>\n\n"
        f"{ch_part}{reward_line}\n\n"
        "После подписки нажми <b>«✅ Я подписался — проверить»</b> и отправь фото заново.\n"
        "<i>Скан не списан.</i>"
    )
    return text, kb
# ... existing code ...
def build_channel_bonus_screen():
    channels = get_required_bonus_channels()
    valid_channels = [ch for ch in channels if is_valid_button_url(ch.get("url"))]
    rew_lbl = format_op_reward_label()
    kb = InlineKeyboardMarkup(row_width=1)
    for ch in valid_channels:
        btn_lbl = f"📢 {ch['title']}" if len(valid_channels) > 1 else f"📢 Подписаться: {ch['title']}"
        kb.add(InlineKeyboardButton(btn_lbl[:60], url=ch["url"]))
    kb.add(InlineKeyboardButton("✅ Проверить подписку и забрать", callback_data="channel:check"))
    kb.add(InlineKeyboardButton("⬅️ Назад", callback_data="menu:home"))

    if len(valid_channels) == 1:
        step1 = f"1. Подпишись на канал <b>{html.escape(valid_channels[0]['title'])}</b> по кнопке ниже"
    elif valid_channels:
        ch_list = "\n".join(f"• <b>{html.escape(ch['title'])}</b>" for ch in valid_channels)
        step1 = f"1. Подпишись на все каналы ({len(valid_channels)} шт.):\n{ch_list}"
    else:
        step1 = "1. Подпишись на обязательные каналы"

    text = (
        f"<b>📢 Бонус: {html.escape(rew_lbl)}</b>\n\n"
        f"{step1}\n\n"
        "2. Нажми «✅ Проверить подписку и забрать» — награда зачислится мгновенно!"
    )
    return text, kb
# ... existing code ...
    lines.append(
        "\n<b>Быстрое добавление:</b> нажми кнопку <b>«➕ Добавить спонсора»</b> ниже.\n"
        "<b>Или командой (награду можно дописать в конце: +1, +2, 24ч):</b>\n"
        "• <code>. добавить спонсора @channel [https://t.me/+ссылка] Название +1</code>\n"
        "• <code>. добавить спонсора -1001234567890 https://t.me/+ссылка Название +1</code>\n"
        "• <code>. добавить спонсора https://t.me/+ссылка Название +1</code>\n"
        "• <code>. награда оп 1|2|24ч|выкл</code> | <code>. новая волна оп</code>"
    )

    kb = InlineKeyboardMarkup(row_width=2)
    kb.row(InlineKeyboardButton("➕ Добавить спонсора", callback_data="staff:sp_add"))
    kb.row(
        InlineKeyboardButton("🎁 +1 рейт", callback_data="staff:op_rew:scans:1"),
        InlineKeyboardButton("🎁 +2 рейта", callback_data="staff:op_rew:scans:2"),
    )
    kb.row(
        InlineKeyboardButton("👑 PRO 24ч", callback_data="staff:op_rew:pro_sec:86400"),
        InlineKeyboardButton("⛔️ Без награды", callback_data="staff:op_rew:none:0"),
    )
    kb.row(InlineKeyboardButton("🔄 Новая волна бонусов", callback_data="staff:op_wave"))
    for sp in sponsors[:10]:
        sid = sp["id"]
        tog_lbl = f"⛔️ Выкл №{sid}" if sp["is_active"] else f"✅ Вкл №{sid}"
        tog_val = 0 if sp["is_active"] else 1
        kb.row(
            InlineKeyboardButton(tog_lbl, callback_data=f"staff:sp_toggle:{sid}:{tog_val}"),
            InlineKeyboardButton(f"🗑 Удалить №{sid}", callback_data=f"staff:sp_del:{sid}"),
        )
    kb.row(InlineKeyboardButton("⬅️ В админ-панель", callback_data="staff:home"))
    return "\n".join(lines), kb


def _build_sponsor_wizard_title_screen(state):
    cid = state.get("chat_id") or ""
    url = state.get("url") or ""
    auto_title = (state.get("auto_title") or "").strip()
    default_title = auto_title or cid or "Канал спонсора"

    target_line = f"<code>{html.escape(cid)}</code>\n🔗 <code>{html.escape(url)}</code>" if cid else f"🔗 <code>{html.escape(url)}</code>"
    text = (
        "<b>➕ Добавление спонсора — шаг 2 из 3</b>\n\n"
        f"Канал/ссылка приняты:\n{target_line}\n\n"
        "Отправь <b>название кнопки</b> для пользователей (например: <code>Наш спонсор</code>) "
        "или нажми кнопку ниже, чтобы оставить название по умолчанию:"
    )
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton(f"✅ Оставить: {default_title[:36]}", callback_data="staff:sp_title_auto"))
    kb.add(InlineKeyboardButton("❌ Отмена", callback_data="staff:sp_cancel"))
    return text, kb


def _build_sponsor_wizard_reward_screen(state):
    cid = state.get("chat_id") or ""
    url = state.get("url") or ""
    title = state.get("title") or "Канал спонсора"
    cur_cfg = get_op_reward_config()
    cur_lbl = format_op_reward_label(cur_cfg)

    mode_line = f"Канал: <code>{html.escape(cid)}</code>\n" if cid else "Режим: <i>только спецссылка</i>\n"
    text = (
        "<b>➕ Добавление спонсора — шаг 3 из 3</b>\n\n"
        f"Название: <b>{html.escape(title)}</b>\n"
        f"{mode_line}"
        f"Ссылка: <code>{html.escape(url)}</code>\n\n"
        f"Выбери <b>награду за подписку на все каналы</b> кнопкой ниже "
        f"(сейчас: <b>{html.escape(cur_lbl)}</b>) или отправь свой вариант текстом "
        "(например: <code>1</code>, <code>3</code>, <code>12ч</code>, <code>выкл</code>):"
    )
    kb = InlineKeyboardMarkup(row_width=2)
    kb.row(
        InlineKeyboardButton("🎁 +1 рейт", callback_data="staff:sp_fin:scans:1"),
        InlineKeyboardButton("🎁 +2 рейта", callback_data="staff:sp_fin:scans:2"),
    )
    kb.row(
        InlineKeyboardButton("🎁 +3 рейта", callback_data="staff:sp_fin:scans:3"),
        InlineKeyboardButton("👑 PRO 24ч", callback_data="staff:sp_fin:pro_sec:86400"),
    )
    kb.row(InlineKeyboardButton(f"🔄 Оставить текущую ({cur_lbl})"[:58], callback_data="staff:sp_fin:keep:0"))
    kb.row(InlineKeyboardButton("⛔️ Без награды", callback_data="staff:sp_fin:none:0"))
    kb.row(InlineKeyboardButton("❌ Отмена", callback_data="staff:sp_cancel"))
    return text, kb


def _finish_sponsor_wizard(chat_id, uid, state, reward_mode, reward_val=0, source_message=None):
    clear_awaiting_sponsor(uid)
    cid = state.get("chat_id") or ""
    url = state.get("url") or ""
    title = (state.get("title") or "").strip() or cid or "Канал спонсора"
    chat_ok = bool(state.get("chat_ok"))

    try:
        sid = add_sponsor_db(cid, url, title)
    except Exception as err:
        send_or_edit_screen(
            chat_id,
            f"⚠️ Не удалось добавить спонсора: {html.escape(str(err))}",
            source_message=source_message,
        )
        return

    if reward_mode == "keep":
        cur_cfg = get_op_reward_config()
        reward_note = f"🎁 Награда за ОП осталась прежней: <b>{html.escape(format_op_reward_label(cur_cfg))}</b> (волна №{cur_cfg['wave']})."
    elif reward_mode == "none":
        set_op_reward_config("none", 0, bump_wave=False)
        reward_note = "🎁 Награда за ОП: <b>отключена</b>."
    else:
        new_cfg = set_op_reward_config(reward_mode, int(reward_val), bump_wave=True)
        reward_note = (
            f"🎁 Награда за подписку на все каналы: <b>{html.escape(format_op_reward_label(new_cfg))}</b> "
            f"(открыта <b>волна №{new_cfg['wave']}</b>)."
        )

    shown_url = url or (f"https://t.me/{cid.lstrip('@')}" if cid.startswith("@") else "")
    warn = ""
    if cid and not chat_ok:
        warn = "\n\n⚠️ <i>Бот пока не видит этот канал — добавь бота администратором туда для автоматической проверки подписок!</i>"
    elif not cid:
        warn = "\n\nℹ️ <i>Добавлено в режиме «только ссылка»: кнопка покажется всем юзерам до подтверждения, без API-проверки подписки.</i>"

    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("➕ Добавить ещё спонсора", callback_data="staff:sp_add"))
    kb.add(InlineKeyboardButton("🤝 К списку спонсоров", callback_data="staff:sponsors"))
    kb.add(InlineKeyboardButton("⬅️ В админ-панель", callback_data="staff:home"))

    send_or_edit_screen(
        chat_id,
        f"✅ <b>Спонсор №{sid} успешно добавлен!</b>\n\n"
        f"Название: <b>{html.escape(title)}</b>\n"
        + (f"Канал: <code>{html.escape(cid)}</code>\n" if cid else "")
        + f"Ссылка: <code>{html.escape(shown_url)}</code>\n"
        f"{reward_note}{warn}",
        reply_markup=kb,
        source_message=source_message,
    )


def _handle_sponsor_wizard_text(message, text):
    uid = message.from_user.id
    chat_id = message.chat.id
    st = get_awaiting_sponsor(uid)
    if not st:
        return False

    step = st.get("step")
    cancel_kb = InlineKeyboardMarkup(row_width=1)
    cancel_kb.add(InlineKeyboardButton("❌ Отмена", callback_data="staff:sp_cancel"))

    if step == "target":
        parts = text.split()
        raw_first = parts[0].strip()
        rest = parts[1:]
        norm_cid = normalize_sponsor_chat_id(raw_first)
        raw_first_url = normalize_tg_url(raw_first)
        url_arg = ""

        if norm_cid:
            if rest and is_valid_button_url(normalize_tg_url(rest[0])):
                url_arg = normalize_tg_url(rest[0])
                rest = rest[1:]
            elif norm_cid.startswith("-"):
                set_awaiting_sponsor(uid, {"step": "url", "chat_id": norm_cid})
                safe_send_message(
                    chat_id,
                    f"<b>➕ Добавление спонсора — шаг 1 из 3</b>\n\n"
                    f"ID приватного канала принят: <code>{html.escape(norm_cid)}</code>\n"
                    "Теперь отправь пригласительную ссылку на него (например: <code>https://t.me/+ссылка</code>):",
                    parse_mode="HTML",
                    reply_markup=cancel_kb,
                )
                return True
            else:
                url_arg = f"https://t.me/{norm_cid.lstrip('@')}"
        elif is_valid_button_url(raw_first_url):
            url_arg = raw_first_url
        else:
            safe_send_message(
                chat_id,
                "⚠️ Не распознал канал или ссылку.\n"
                "Отправь <code>@channel</code>, ID (<code>-100...</code>) или ссылку <code>https://t.me/...</code>:",
                parse_mode="HTML",
                reply_markup=cancel_kb,
            )
            return True

        auto_title = ""
        chat_ok = False
        if norm_cid:
            try:
                ch_info = bot.get_chat(parse_chat_id_for_api(norm_cid))
                chat_ok = True
                auto_title = (getattr(ch_info, "title", "") or "").strip()[:64]
            except Exception:
                chat_ok = False

        if rest:
            title_inline = " ".join(rest).strip()[:64]
            new_st = {
                "step": "reward",
                "chat_id": norm_cid,
                "url": url_arg,
                "title": title_inline,
                "auto_title": auto_title,
                "chat_ok": chat_ok,
            }
            set_awaiting_sponsor(uid, new_st)
            t, kb = _build_sponsor_wizard_reward_screen(new_st)
            safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
            return True

        new_st = {
            "step": "title",
            "chat_id": norm_cid,
            "url": url_arg,
            "auto_title": auto_title,
            "chat_ok": chat_ok,
        }
        set_awaiting_sponsor(uid, new_st)
        t, kb = _build_sponsor_wizard_title_screen(new_st)
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if step == "url":
        parts = text.split()
        u = normalize_tg_url(parts[0])
        if not is_valid_button_url(u):
            safe_send_message(
                chat_id,
                "⚠️ Укажи корректную ссылку, начинающуюся с <code>https://t.me/...</code>:",
                parse_mode="HTML",
                reply_markup=cancel_kb,
            )
            return True

        norm_cid = st.get("chat_id") or ""
        auto_title = ""
        chat_ok = False
        if norm_cid:
            try:
                ch_info = bot.get_chat(parse_chat_id_for_api(norm_cid))
                chat_ok = True
                auto_title = (getattr(ch_info, "title", "") or "").strip()[:64]
            except Exception:
                chat_ok = False

        rest = parts[1:]
        if rest:
            title_inline = " ".join(rest).strip()[:64]
            new_st = {
                "step": "reward",
                "chat_id": norm_cid,
                "url": u,
                "title": title_inline,
                "auto_title": auto_title,
                "chat_ok": chat_ok,
            }
            set_awaiting_sponsor(uid, new_st)
            t, kb = _build_sponsor_wizard_reward_screen(new_st)
            safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
            return True

        new_st = {
            "step": "title",
            "chat_id": norm_cid,
            "url": u,
            "auto_title": auto_title,
            "chat_ok": chat_ok,
        }
        set_awaiting_sponsor(uid, new_st)
        t, kb = _build_sponsor_wizard_title_screen(new_st)
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if step == "title":
        title = text.strip()[:64]
        if not title:
            safe_send_message(chat_id, "⚠️ Название не может быть пустым. Отправь текст:", reply_markup=cancel_kb)
            return True
        st["step"] = "reward"
        st["title"] = title
        set_awaiting_sponsor(uid, st)
        t, kb = _build_sponsor_wizard_reward_screen(st)
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if step == "reward":
        low_r = text.strip().lower()
        if low_r in ("оставить", "текущая", "пропустить", "skip", "keep"):
            _finish_sponsor_wizard(chat_id, uid, st, "keep", 0)
            return True
        rtype, rval = parse_op_reward_token(text.split()[0], allow_plain_int=True)
        if rtype is None:
            safe_send_message(
                chat_id,
                "⚠️ Не понял формат награды. Нажми кнопку выше или напиши, например: <code>1</code>, <code>2</code>, <code>24ч</code>, <code>выкл</code> или <code>оставить</code>.",
                parse_mode="HTML",
                reply_markup=cancel_kb,
            )
            return True
        _finish_sponsor_wizard(chat_id, uid, st, rtype, rval)
        return True

    return False
# ... existing code ...
        with db_conn() as conn:
            conn.cursor().execute(
                "UPDATE users SET is_premium = 0, pro_tier = 0, pro_until = 0, pro_source = '', pro_daily_limit = 0, pro_reminded_until = 0, daily_used = 0, daily_reset_date = '' WHERE user_id = ?",
                (tid,),
            )
        safe_send_message(chat_id, f"✅ PRO снят у пользователя <code>{tid}</code>.", parse_mode="HTML")
        return True
# ... existing code ...
            ensure_user(tid)
            with db_conn() as conn:
                conn.cursor().execute(
                    "UPDATE users SET is_premium = 1, pro_tier = 2, pro_until = 0, pro_source = 'admin', pro_daily_limit = 0, pro_reminded_until = 0, daily_used = 0, daily_reset_date = '' WHERE user_id = ?",
                    (tid,),
                )
            safe_send_message(tid, "💎 Администратор выдал тебе <b>PRO Навсегда</b>!", parse_mode="HTML")
            safe_send_message(chat_id, f"✅ Выдан <b>PRO Навсегда</b> пользователю <code>{tid}</code>.", parse_mode="HTML")
            return True
# ... existing code ...
        if data == "staff:sponsors":
            clear_awaiting_sponsor(uid)
            safe_answer_cb(call.id)
            t, kb = build_sponsors_admin_screen()
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data == "staff:sp_add":
            clear_pending_modes(uid)
            set_awaiting_sponsor(uid, {"step": "target"})
            safe_answer_cb(call.id)
            kb = InlineKeyboardMarkup(row_width=1)
            kb.add(InlineKeyboardButton("❌ Отмена", callback_data="staff:sp_cancel"))
            send_or_edit_screen(
                chat_id,
                "<b>➕ Добавление спонсора — шаг 1 из 3</b>\n\n"
                "Отправь ссылку на канал, <code>@username</code> или ID (можно сразу с спецссылкой через пробел):\n"
                "• Публичный канал: <code>@channel</code>\n"
                "• Канал + спецссылка (учёт прихода + проверка): <code>@channel https://t.me/+ссылка</code>\n"
                "• Приватный + спецссылка: <code>-1001234567890 https://t.me/+ссылка</code>\n"
                "• Просто спецссылка: <code>https://t.me/+ссылка</code>",
                reply_markup=kb,
                source_message=src_msg,
            )
            return

        if data == "staff:sp_cancel":
            clear_awaiting_sponsor(uid)
            safe_answer_cb(call.id, "Отменено")
            t, kb = build_sponsors_admin_screen()
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data == "staff:sp_title_auto":
            st = get_awaiting_sponsor(uid)
            if not st or st.get("step") != "title":
                safe_answer_cb(call.id, "Сессия добавления истекла — начни заново.", show_alert=True)
                return
            default_title = (st.get("auto_title") or st.get("chat_id") or "Канал спонсора")[:64]
            st["step"] = "reward"
            st["title"] = default_title
            set_awaiting_sponsor(uid, st)
            safe_answer_cb(call.id)
            t, kb = _build_sponsor_wizard_reward_screen(st)
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data.startswith("staff:sp_fin:"):
            parts = data.split(":")
            if len(parts) == 4 and parts[3].isdigit():
                st = get_awaiting_sponsor(uid)
                if not st or st.get("step") != "reward":
                    safe_answer_cb(call.id, "Сессия добавления истекла — начни заново.", show_alert=True)
                    return
                safe_answer_cb(call.id, "Спонсор сохранён!")
                _finish_sponsor_wizard(chat_id, uid, st, parts[2], int(parts[3]), source_message=src_msg)
                return
            safe_answer_cb(call.id)
            return

        if data.startswith("staff:sp_toggle:"):
            parts = data.split(":")
            if len(parts) == 4 and parts[2].isdigit():
                enable = parts[3] == "1"
                ok = toggle_sponsor_active_db(parts[2], enable)
                safe_answer_cb(call.id, ("Спонсор включён" if enable else "Спонсор отключён") if ok else "Не найден")
                t, kb = build_sponsors_admin_screen()
                send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
                return
            safe_answer_cb(call.id)
            return

        if data.startswith("staff:sp_del:"):
            sp_id = data.split(":", 2)[2]
            ok = delete_sponsor_db(sp_id)
            safe_answer_cb(call.id, "Спонсор удалён" if ok else "Спонсор не найден")
            t, kb = build_sponsors_admin_screen()
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data.startswith("staff:op_rew:"):
            parts = data.split(":")
            if len(parts) == 4 and parts[3].isdigit():
                new_cfg = set_op_reward_config(parts[2], int(parts[3]), bump_wave=False)
                safe_answer_cb(call.id, f"Награда: {format_op_reward_label(new_cfg)}")
                t, kb = build_sponsors_admin_screen()
                send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
                return
            safe_answer_cb(call.id)
            return

        if data == "staff:op_wave":
            new_cfg = bump_op_reward_wave()
            safe_answer_cb(call.id, f"Открыта волна №{new_cfg['wave']}!", show_alert=True)
            t, kb = build_sponsors_admin_screen()
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data == "staff:promos":
            safe_answer_cb(call.id)
            t, kb = build_promos_admin_screen()
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data == "staff:mods":
# ... existing code ...
    if is_admin(uid) and is_awaiting_model(uid) and not text.startswith("."):
        clear_awaiting_model(uid)
        parsed = parse_models_input(text)
        if not parsed:
            safe_send_message(chat_id, "⚠️ Некорректное имя модели. Отмена.")
            return
        saved = set_active_models(parsed)
        safe_send_message(chat_id, f"✅ Активные модели обновлены: <code>{html.escape(', '.join(saved))}</code>", parse_mode="HTML")
        return

    if is_admin(uid) and is_awaiting_sponsor(uid) and not text.startswith("."):
        if _handle_sponsor_wizard_text(message, text):
            return

    if is_staff(uid) and text.startswith("."):
        if handle_dot_staff_command(message):
            return
# ... existing code ...