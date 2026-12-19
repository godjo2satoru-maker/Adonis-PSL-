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
    raw = (identifier or "").strip().strip(",.;:")
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)

    low = raw.lower()
    if low.startswith(("https://t.me/", "http://t.me/", "t.me/", "https://telegram.me/", "http://telegram.me/", "telegram.me/")):
        slug = re.split(r"(?:t|telegram)\.me/", raw, maxsplit=1, flags=re.IGNORECASE)[1]
        raw = slug.split("?", 1)[0].strip("/").split("/", 1)[0]

    uname = raw.lstrip("@").lower()
    if not uname:
        return None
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


def revoke_scans_from_user(user_id, amount=None):
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT COALESCE(free_limit, 0) FROM users WHERE user_id = ?", (user_id,))
        row = c.fetchone()
        if not row:
            return 0, 0
        cur_lim = max(0, int(row[0]))
        if amount is None:
            removed = cur_lim
            new_lim = 0
        else:
            take = max(0, int(amount))
            removed = min(cur_lim, take)
            new_lim = max(0, cur_lim - take)
        c.execute("UPDATE users SET free_limit = ? WHERE user_id = ?", (new_lim, user_id))
    return removed, new_lim


def revoke_pro_from_user(user_id, duration_sec=None):
    now = int(time.time())
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            "SELECT COALESCE(pro_tier, 0), COALESCE(pro_until, 0) FROM users WHERE user_id = ?",
            (user_id,),
        )
        row = c.fetchone()
        if not row:
            return "none", 0
        cur_tier = int(row[0] or 0)
        cur_until = int(row[1] or 0)
        is_active = cur_tier == 2 or (cur_tier in (1, 3) and (cur_until == 0 or cur_until > now))
        if not is_active:
            c.execute(
                "UPDATE users SET is_premium = 0, pro_tier = 0, pro_until = 0, pro_source = '', pro_daily_limit = 0, pro_reminded_until = 0, daily_used = 0, daily_reset_date = '' WHERE user_id = ?",
                (user_id,),
            )
            return "none", 0

        if duration_sec is None or cur_tier == 2 or cur_until == 0:
            c.execute(
                "UPDATE users SET is_premium = 0, pro_tier = 0, pro_until = 0, pro_source = '', pro_daily_limit = 0, pro_reminded_until = 0, daily_used = 0, daily_reset_date = '' WHERE user_id = ?",
                (user_id,),
            )
            return "removed", 0

        sec = max(60, int(duration_sec))
        new_until = cur_until - sec
        if new_until <= now + 30:
            c.execute(
                "UPDATE users SET is_premium = 0, pro_tier = 0, pro_until = 0, pro_source = '', pro_daily_limit = 0, pro_reminded_until = 0, daily_used = 0, daily_reset_date = '' WHERE user_id = ?",
                (user_id,),
            )
            return "removed", 0

        c.execute(
            "UPDATE users SET pro_until = ?, pro_reminded_until = 0 WHERE user_id = ?",
            (new_until, user_id),
        )
        return "reduced", new_until


def revoke_plan_from_user(user_id, plan_id):
    plan = get_plan_any(plan_id)
    if not plan:
        return False, "Тариф не найден."
    ptype = plan["type"]
    if ptype == "pack":
        amt = max(1, int(plan["amount"]))
        removed, new_lim = revoke_scans_from_user(user_id, amt)
        return True, f"списано {removed} сканов (остаток: {new_lim})"
    if ptype == "pro_life":
        st, _ = revoke_pro_from_user(user_id, duration_sec=None)
        return True, ("PRO Навсегда снят" if st != "none" else "активного PRO не было")
    dur_sec = (
        max(1, int(plan["amount"])) * 3600
        if ptype == "pro_hours"
        else max(1, int(plan["amount"])) * 86400
    )
    st, new_until = revoke_pro_from_user(user_id, duration_sec=dur_sec)
    if st == "reduced":
        return True, f"срок PRO сокращён на {format_duration_human(dur_sec)} (до {format_datetime_from_ts(new_until)})"
    if st == "removed":
        return True, "PRO полностью снят"
    return True, "активного PRO не было"


def revoke_all_from_user(user_id):
    removed_scans, _ = revoke_scans_from_user(user_id, amount=None)
    pro_st, _ = revoke_pro_from_user(user_id, duration_sec=None)
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT COALESCE(active_promo, '') FROM users WHERE user_id = ?", (user_id,))
        row = c.fetchone()
        old_promo = (row[0] or "").strip() if row else ""
        c.execute("UPDATE users SET active_promo = '' WHERE user_id = ?", (user_id,))
    return removed_scans, (pro_st != "none"), old_promo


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
    if not s:
        return None

    word_map = {
        "минута": 60,
        "минуту": 60,
        "час": 3600,
        "сутки": 86400,
        "суток": 86400,
        "день": 86400,
        "неделя": 7 * 86400,
        "неделю": 7 * 86400,
        "месяц": 30 * 86400,
        "полгода": 180 * 86400,
        "год": 365 * 86400,
        "pro24h": 86400,
        "pro24ч": 86400,
        "pro7": 7 * 86400,
        "pro14": 14 * 86400,
        "pro30": 30 * 86400,
        "pro180": 180 * 86400,
    }
    if s in word_map:
        return word_map[s]

    m = re.fullmatch(
        r"(?:(?:pro|про|прем)[:_\-]?)?(\d{1,5})(м|мин|минута|минуты|минут|m|min|mins|ч|час|часа|часов|h|hr|hrs|д|дн|день|дня|дней|сут|сутки|суток|d|day|days|н|нед|неделя|недели|недель|неделю|w|week|weeks|мес|месяц|месяца|месяцев|mo|mon|month|months|г|год|года|лет|y|yr|year|years)",
        s,
    )
    if not m:
        return None
    val = int(m.group(1))
    unit = m.group(2)
    if val <= 0:
        return None
    if unit in ("м", "мин", "минута", "минуты", "минут", "m", "min", "mins"):
        secs = val * 60
    elif unit in ("ч", "час", "часа", "часов", "h", "hr", "hrs"):
        secs = val * 3600
    elif unit in ("н", "нед", "неделя", "недели", "недель", "неделю", "w", "week", "weeks"):
        secs = val * 7 * 86400
    elif unit in ("мес", "месяц", "месяца", "месяцев", "mo", "mon", "month", "months"):
        secs = val * 30 * 86400
    elif unit in ("г", "год", "года", "лет", "y", "yr", "year", "years"):
        secs = val * 365 * 86400
    else:
        secs = val * 86400
    return min(secs, 3650 * 86400)


def parse_duration_from_tokens(tokens):
    cleaned = [t.strip().lower() for t in (tokens or []) if t and t.strip()]
    cleaned = [t for t in cleaned if t not in ("на", "за", "срок", "сроком", "длительностью")]
    if not cleaned:
        return None, False

    if any(t in ("навсегда", "life", "forever", "∞", "pro_life", "prolife") for t in cleaned):
        return 0, True

    if len(cleaned) >= 2 and cleaned[0].isdigit():
        sec = parse_promo_duration_token(f"{cleaned[0]}{cleaned[1]}")
        if sec:
            return sec, False

    sec = parse_promo_duration_token("".join(cleaned))
    if sec:
        return sec, False

    for tok in cleaned:
        sec = parse_promo_duration_token(tok)
        if sec:
            return sec, False
        if tok.isdigit() and 1 <= int(tok) <= 3650:
            return int(tok) * 86400, False

    return None, False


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


def revoke_promocode_from_user(user_id, raw_code=None):
    code = (raw_code or "").strip().upper()
    with db_conn() as conn:
        c = conn.cursor()
        if not code:
            c.execute("SELECT COALESCE(active_promo, '') FROM users WHERE user_id = ?", (user_id,))
            row = c.fetchone()
            cur_active = (row[0] or "").strip().upper() if row else ""
            if not cur_active:
                return False, "У пользователя нет активного скидочного промокода. Чтобы отозвать конкретный промокод, укажи его код."
            c.execute("UPDATE users SET active_promo = '' WHERE user_id = ?", (user_id,))
            return True, f"Скидочный промокод <code>{html.escape(cur_active)}</code> снят с пользователя."

        c.execute(
            "SELECT promo_type, value, COALESCE(extra_data, '') FROM promocodes WHERE code = ?",
            (code,),
        )
        prow = c.fetchone()
        c.execute("SELECT COALESCE(active_promo, '') FROM users WHERE user_id = ?", (user_id,))
        urow = c.fetchone()
        was_active = bool(urow and (urow[0] or "").strip().upper() == code)
        if was_active:
            c.execute("UPDATE users SET active_promo = '' WHERE user_id = ?", (user_id,))

        c.execute("DELETE FROM promo_uses WHERE code = ? AND user_id = ?", (code, user_id))
        was_used = c.rowcount > 0
        if was_used:
            c.execute(
                "UPDATE promocodes SET used_count = MAX(0, COALESCE(used_count, 0) - 1) WHERE code = ?",
                (code,),
            )

    if not was_active and not was_used:
        return False, f"Пользователь не активировал промокод <code>{html.escape(code)}</code>."

    effects = []
    if was_active:
        effects.append("активная скидка снята")
    if was_used:
        effects.append("активация сброшена")
        if prow:
            ptype, val, extra_data = prow
            if ptype == "scans":
                rem, new_lim = revoke_scans_from_user(user_id, int(val))
                effects.append(f"списано {rem} сканов (остаток: {new_lim})")
            elif ptype == "pro_life":
                st, _ = revoke_pro_from_user(user_id, duration_sec=None)
                if st != "none":
                    effects.append("PRO Навсегда снят")
            elif ptype in ("pro_days", "pro_sec"):
                dur_sec = int(val) if ptype == "pro_sec" else int(val) * 86400
                st, new_until = revoke_pro_from_user(user_id, duration_sec=dur_sec)
                if st == "reduced":
                    effects.append(f"PRO сокращён на {format_duration_human(dur_sec)} (до {format_datetime_from_ts(new_until)})")
                elif st == "removed":
                    effects.append("PRO снят")
            elif ptype == "plan" and extra_data:
                _, desc = revoke_plan_from_user(user_id, extra_data)
                effects.append(desc)

    return True, f"Промокод <code>{html.escape(code)}</code> отозван ({'; '.join(effects)})."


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
    scale = max(1e-5, float(cheek_w))

    ang_eyes_in = math.atan2(
        aligned_pts[362][1] - aligned_pts[133][1],
        max(1.0, aligned_pts[362][0] - aligned_pts[133][0]),
    )
    ang_cheeks = math.atan2(
        aligned_pts[454][1] - aligned_pts[234][1],
        max(1.0, aligned_pts[454][0] - aligned_pts[234][0]),
    )
    ang_mouth = math.atan2(
        aligned_pts[291][1] - aligned_pts[61][1],
        max(1.0, aligned_pts[291][0] - aligned_pts[61][0]),
    )
    ang_mid = math.atan2(
        aligned_pts[9][0] - aligned_pts[152][0],
        max(1.0, aligned_pts[152][1] - aligned_pts[9][1]),
    )
    res_roll = max(
        -0.12,
        min(
            0.12,
            0.25 * ang_eyes_in + 0.25 * ang_cheeks + 0.10 * ang_mouth + 0.10 * ang_mid,
        ),
    )

    if abs(res_roll) > 1e-4:
        cos_a = math.cos(-res_roll)
        sin_a = math.sin(-res_roll)
        pts = [
            (x * cos_a - y * sin_a, x * sin_a + y * cos_a)
            for x, y in aligned_pts
        ]
    else:
        pts = aligned_pts

    mid_indices = [10, 9, 168, 6, 1, 2, 0, 152]
    mid_x = float(np.median([pts[i][0] for i in mid_indices]))

    zone_pairs = {
        "eyes": [(33, 263), (133, 362), (159, 386), (145, 374), (130, 359)],
        "brows": [(70, 300), (105, 334), (107, 336), (46, 276)],
        "nose_mouth": [(64, 294), (98, 327), (61, 291), (37, 267), (84, 314)],
        "contour": [(234, 454), (132, 361), (172, 397), (149, 378)],
    }

    yaw_abs = abs(float(yaw_deg))
    yaw_x_weight = max(0.48, 1.0 - max(0.0, yaw_abs - 3.0) * 0.032)

    l_eh = (
        abs(pts[145][1] - pts[159][1])
        + abs(pts[153][1] - pts[158][1])
        + abs(pts[144][1] - pts[160][1])
    ) / 3.0
    r_eh = (
        abs(pts[374][1] - pts[386][1])
        + abs(pts[380][1] - pts[385][1])
        + abs(pts[373][1] - pts[387][1])
    ) / 3.0
    eh_diff = abs(l_eh - r_eh) / max(1.0, (l_eh + r_eh) * 0.5)

    l_ew = math.hypot(pts[133][0] - pts[33][0], pts[133][1] - pts[33][1])
    r_ew = math.hypot(pts[263][0] - pts[362][0], pts[263][1] - pts[362][1])
    ew_diff = abs(l_ew - r_ew) / max(1.0, (l_ew + r_ew) * 0.5) * yaw_x_weight

    lt_deg = math.degrees(math.atan2(pts[133][1] - pts[33][1], max(1.0, pts[133][0] - pts[33][0])))
    rt_deg = math.degrees(math.atan2(pts[362][1] - pts[263][1], max(1.0, pts[263][0] - pts[362][0])))
    tilt_diff = abs(lt_deg - rt_deg)

    l_bg = max(1.0, pts[159][1] - (pts[52][1] + pts[65][1]) * 0.5)
    r_bg = max(1.0, pts[386][1] - (pts[282][1] + pts[295][1]) * 0.5)
    bg_diff = abs(l_bg - r_bg) / max(1.0, (l_bg + r_bg) * 0.5)

    l_nw = abs(pts[2][0] - pts[64][0])
    r_nw = abs(pts[294][0] - pts[2][0])
    nw_diff = abs(l_nw - r_nw) / max(1.0, (l_nw + r_nw) * 0.5) * yaw_x_weight

    l_mw = abs(pts[0][0] - pts[61][0])
    r_mw = abs(pts[291][0] - pts[0][0])
    mw_diff = abs(l_mw - r_mw) / max(1.0, (l_mw + r_mw) * 0.5) * yaw_x_weight
    mouth_slant = abs(pts[61][1] - pts[291][1]) / max(1.0, abs(pts[291][0] - pts[61][0]))

    jaw_y_diff = abs(pts[172][1] - pts[397][1]) / scale
    jaw_x_diff = abs(abs(mid_x - pts[172][0]) - abs(pts[397][0] - mid_x)) / scale * yaw_x_weight

    local_pen = {
        "eyes": min(
            8.0,
            max(0.0, eh_diff - 0.03) * 28.0
            + max(0.0, ew_diff - 0.025) * 22.0
            + max(0.0, tilt_diff - 1.2) * 0.9,
        ),
        "brows": min(7.0, max(0.0, bg_diff - 0.04) * 20.0),
        "nose_mouth": min(
            7.0,
            max(0.0, nw_diff - 0.04) * 16.0
            + max(0.0, mw_diff - 0.04) * 16.0
            + max(0.0, mouth_slant - 0.025) * 35.0,
        ),
        "contour": min(
            6.0,
            max(0.0, jaw_y_diff - 0.012) * 140.0
            + max(0.0, jaw_x_diff - 0.015) * 120.0,
        ),
    }

    zone_scores = {}
    for zname, pairs in zone_pairs.items():
        z_errs = []
        for l_idx, r_idx in pairs:
            lx, ly = pts[l_idx][0], pts[l_idx][1]
            rx, ry = pts[r_idx][0], pts[r_idx][1]
            dl = abs(mid_x - lx)
            dr = abs(rx - mid_x)
            err_x = abs(dl - dr) / scale * yaw_x_weight
            err_y = abs(ly - ry) / scale * 1.35
            z_errs.append(math.hypot(err_x, err_y))
        if z_errs:
            z_mean = float(np.mean(z_errs))
            z_p80 = float(np.percentile(z_errs, 80))
            z_comb = 0.55 * z_mean + 0.45 * z_p80
        else:
            z_comb = 0.02
        z_pct = 98.5 - z_comb * 720.0 - local_pen.get(zname, 0.0)
        zone_scores[zname] = round(max(62.0, min(96.5, z_pct)), 1)

    axis_x = (pts[10][0] + pts[9][0] + pts[168][0]) / 3.0
    mouth_cx = (pts[0][0] + pts[17][0]) * 0.5
    nose_yaw_tol = min(0.018, yaw_abs * 0.0014)
    dev_nose = max(0.0, abs(pts[1][0] - axis_x) / scale - nose_yaw_tol) * yaw_x_weight
    dev_phil = abs(pts[2][0] - axis_x) / scale * yaw_x_weight
    dev_mouth = abs(mouth_cx - axis_x) / scale * yaw_x_weight
    dev_chin = abs(pts[152][0] - axis_x) / scale * yaw_x_weight
    axis_dev = 0.30 * dev_nose + 0.15 * dev_phil + 0.25 * dev_mouth + 0.30 * dev_chin
    axis_peak = max(dev_nose, dev_phil, dev_mouth, dev_chin)
    axis_metric = 0.6 * axis_dev + 0.4 * axis_peak
    axis_penalty = min(14.0, max(0.0, axis_metric - 0.005) * 260.0)

    overall = (
        zone_scores["eyes"] * 0.34
        + zone_scores["brows"] * 0.18
        + zone_scores["nose_mouth"] * 0.22
        + zone_scores["contour"] * 0.26
    ) - axis_penalty
    if overall < 76.0:
        overall = 76.0 - (76.0 - overall) * 0.65
    overall = round(max(65.0, min(96.5, overall)), 1)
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

    frame_vals = [params[k] for k in ("Скулы", "Подбородок", "Пропорции") if k in params]
    frame_avg = sum(frame_vals) / len(frame_vals) if frame_vals else bone_avg

    if "Гармония" in params:
        if sym_penalty > 0.0:
            params["Гармония"] = round(max(1.0, params["Гармония"] - sym_penalty), 1)
        if frame_avg < 4.8 or bone_avg <= 4.7:
            harm_cap = min(core_avg + 0.15, frame_avg + 0.2)
        elif g == "f" and bone_avg <= 5.3:
            harm_cap = min(core_avg + 0.25, bone_avg + 0.35)
        elif bone_avg <= 5.3:
            harm_cap = min(core_avg + 0.25, bone_avg + 0.40)
        else:
            harm_cap = core_avg + 0.30
        if params["Гармония"] > harm_cap:
            params["Гармония"] = round(harm_cap, 1)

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
            nose_floor = round(min(nose_cap, max(4.4, harmony_ref - 0.5)), 1)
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
            lip_floor = round(min(lip_cap, max(4.4, harmony_ref - 0.5)), 1)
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
        if harmony_ref < 5.5:
            clean_skin_floor = round(min(6.4, max(5.2, harmony_ref + 0.4)), 1)
        elif g == "f":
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

    if frame_avg < 4.8 or bone_avg <= 4.7:
        final_raw = min(final_raw, core_avg + 0.2, frame_avg + 0.2)
    elif bone_avg <= 5.3:
        if g == "f":
            final_raw = min(final_raw, core_avg + 0.25, bone_avg + 0.4)
        else:
            final_raw = min(final_raw, core_avg + 0.25, bone_avg + 0.45)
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
    weights_map = {}
    for label, pattern, weight in cfg["profile_param_rules"]:
        weights_map[label] = weight
        m = re.search(
            rf"(?im)^[\s•\-]*(?:\d+[.)]\s*)?{pattern}[^0-9\n]*?(\d+(?:[.,]\d+)?)\s*(?:/\s*(?:10|8))?",
            raw,
        )
        if m:
            try:
                val = calibrate_single_score(float(m.group(1).replace(",", ".")))
                params[label] = val
            except ValueError:
                continue

    if len(params) < 4:
        return None, None, None, "", {}

    present_w_sum = sum(params[k] * weights_map.get(k, 0.15) for k in params)
    present_w_tot = sum(weights_map.get(k, 0.15) for k in params)
    fallback_val = round(present_w_sum / max(1e-6, present_w_tot), 1)
    for label, _, _ in cfg["profile_param_rules"]:
        if label not in params:
            params[label] = fallback_val

    core_keys = (
        ("Проекция подбородка", "Проекция максиллы", "Чёткость угла челюсти")
        if g == "m"
        else ("Проекция максиллы", "Профиль носа", "Баланс подбородка")
    )
    core_avg = sum(params[k] for k in core_keys) / float(len(core_keys))

    if "Гармония профиля" in params:
        prof_harm_cap = core_avg + 0.15 if core_avg < 4.8 else core_avg + 0.25
        if params["Гармония профиля"] > prof_harm_cap:
            params["Гармония профиля"] = round(prof_harm_cap, 1)

    w_sum = sum(params[label] * weight for label, _, weight in cfg["profile_param_rules"])
    w_tot = sum(weight for _, _, weight in cfg["profile_param_rules"])
    final_raw = w_sum / max(1e-6, w_tot)

    struct_vals = [v for k, v in params.items() if k != "Гармония профиля"]
    min_struct = min(struct_vals) if struct_vals else final_raw
    weak_cnt = sum(1 for v in struct_vals if v <= 5.5)
    low_struct_cnt = sum(1 for v in struct_vals if v <= 4.7)

    if core_avg < 4.8:
        final_raw = min(final_raw, core_avg + 0.15)
    elif final_raw > core_avg + 0.25:
        final_raw = core_avg + 0.25

    if low_struct_cnt >= 2 and final_raw > 4.9:
        final_raw = min(4.9, core_avg + 0.15)
    elif weak_cnt >= 2 and final_raw > 6.0:
        final_raw = min(6.3, 6.0 + (final_raw - 6.0) * 0.35)
    elif min_struct <= 5.4 and final_raw > 6.4:
        final_raw = min(6.7, 6.4 + (final_raw - 6.4) * 0.35)

    if final_raw > 8.5:
        final_raw = 8.5 + (final_raw - 8.5) * 0.35
    final_score = round(max(1.0, min(9.2, final_raw)), 1)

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
    scale = max(1e-5, float(cheek_w))

    ang_eyes_in = math.atan2(
        aligned_pts[362][1] - aligned_pts[133][1],
        max(1.0, aligned_pts[362][0] - aligned_pts[133][0]),
    )
    ang_cheeks = math.atan2(
        aligned_pts[454][1] - aligned_pts[234][1],
        max(1.0, aligned_pts[454][0] - aligned_pts[234][0]),
    )
    ang_mouth = math.atan2(
        aligned_pts[291][1] - aligned_pts[61][1],
        max(1.0, aligned_pts[291][0] - aligned_pts[61][0]),
    )
    ang_mid = math.atan2(
        aligned_pts[9][0] - aligned_pts[152][0],
        max(1.0, aligned_pts[152][1] - aligned_pts[9][1]),
    )
    res_roll = max(
        -0.12,
        min(
            0.12,
            0.25 * ang_eyes_in + 0.25 * ang_cheeks + 0.10 * ang_mouth + 0.10 * ang_mid,
        ),
    )

    if abs(res_roll) > 1e-4:
        cos_a = math.cos(-res_roll)
        sin_a = math.sin(-res_roll)
        pts = [
            (x * cos_a - y * sin_a, x * sin_a + y * cos_a)
            for x, y in aligned_pts
        ]
    else:
        pts = aligned_pts

    mid_indices = [10, 9, 168, 6, 1, 2, 0, 152]
    mid_x = float(np.median([pts[i][0] for i in mid_indices]))

    zone_pairs = {
        "eyes": [(33, 263), (133, 362), (159, 386), (145, 374), (130, 359)],
        "brows": [(70, 300), (105, 334), (107, 336), (46, 276)],
        "nose_mouth": [(64, 294), (98, 327), (61, 291), (37, 267), (84, 314)],
        "contour": [(234, 454), (132, 361), (172, 397), (149, 378)],
    }

    yaw_abs = abs(float(yaw_deg))
    yaw_x_weight = max(0.48, 1.0 - max(0.0, yaw_abs - 3.0) * 0.032)

    l_eh = (
        abs(pts[145][1] - pts[159][1])
        + abs(pts[153][1] - pts[158][1])
        + abs(pts[144][1] - pts[160][1])
    ) / 3.0
    r_eh = (
        abs(pts[374][1] - pts[386][1])
        + abs(pts[380][1] - pts[385][1])
        + abs(pts[373][1] - pts[387][1])
    ) / 3.0
    eh_diff = abs(l_eh - r_eh) / max(1.0, (l_eh + r_eh) * 0.5)

    l_ew = math.hypot(pts[133][0] - pts[33][0], pts[133][1] - pts[33][1])
    r_ew = math.hypot(pts[263][0] - pts[362][0], pts[263][1] - pts[362][1])
    ew_diff = abs(l_ew - r_ew) / max(1.0, (l_ew + r_ew) * 0.5) * yaw_x_weight

    lt_deg = math.degrees(math.atan2(pts[133][1] - pts[33][1], max(1.0, pts[133][0] - pts[33][0])))
    rt_deg = math.degrees(math.atan2(pts[362][1] - pts[263][1], max(1.0, pts[263][0] - pts[362][0])))
    tilt_diff = abs(lt_deg - rt_deg)

    l_bg = max(1.0, pts[159][1] - (pts[52][1] + pts[65][1]) * 0.5)
    r_bg = max(1.0, pts[386][1] - (pts[282][1] + pts[295][1]) * 0.5)
    bg_diff = abs(l_bg - r_bg) / max(1.0, (l_bg + r_bg) * 0.5)

    l_nw = abs(pts[2][0] - pts[64][0])
    r_nw = abs(pts[294][0] - pts[2][0])
    nw_diff = abs(l_nw - r_nw) / max(1.0, (l_nw + r_nw) * 0.5) * yaw_x_weight

    l_mw = abs(pts[0][0] - pts[61][0])
    r_mw = abs(pts[291][0] - pts[0][0])
    mw_diff = abs(l_mw - r_mw) / max(1.0, (l_mw + r_mw) * 0.5) * yaw_x_weight
    mouth_slant = abs(pts[61][1] - pts[291][1]) / max(1.0, abs(pts[291][0] - pts[61][0]))

    jaw_y_diff = abs(pts[172][1] - pts[397][1]) / scale
    jaw_x_diff = abs(abs(mid_x - pts[172][0]) - abs(pts[397][0] - mid_x)) / scale * yaw_x_weight

    local_pen = {
        "eyes": min(
            8.0,
            max(0.0, eh_diff - 0.03) * 28.0
            + max(0.0, ew_diff - 0.025) * 22.0
            + max(0.0, tilt_diff - 1.2) * 0.9,
        ),
        "brows": min(7.0, max(0.0, bg_diff - 0.04) * 20.0),
        "nose_mouth": min(
            7.0,
            max(0.0, nw_diff - 0.04) * 16.0
            + max(0.0, mw_diff - 0.04) * 16.0
            + max(0.0, mouth_slant - 0.025) * 35.0,
        ),
        "contour": min(
            6.0,
            max(0.0, jaw_y_diff - 0.012) * 140.0
            + max(0.0, jaw_x_diff - 0.015) * 120.0,
        ),
    }

    zone_scores = {}
    for zname, pairs in zone_pairs.items():
        z_errs = []
        for l_idx, r_idx in pairs:
            lx, ly = pts[l_idx][0], pts[l_idx][1]
            rx, ry = pts[r_idx][0], pts[r_idx][1]
            dl = abs(mid_x - lx)
            dr = abs(rx - mid_x)
            err_x = abs(dl - dr) / scale * yaw_x_weight
            err_y = abs(ly - ry) / scale * 1.35
            z_errs.append(math.hypot(err_x, err_y))
        if z_errs:
            z_mean = float(np.mean(z_errs))
            z_p80 = float(np.percentile(z_errs, 80))
            z_comb = 0.55 * z_mean + 0.45 * z_p80
        else:
            z_comb = 0.02
        z_pct = 98.5 - z_comb * 720.0 - local_pen.get(zname, 0.0)
        zone_scores[zname] = round(max(62.0, min(96.5, z_pct)), 1)

    axis_x = (pts[10][0] + pts[9][0] + pts[168][0]) / 3.0
    mouth_cx = (pts[0][0] + pts[17][0]) * 0.5
    nose_yaw_tol = min(0.018, yaw_abs * 0.0014)
    dev_nose = max(0.0, abs(pts[1][0] - axis_x) / scale - nose_yaw_tol) * yaw_x_weight
    dev_phil = abs(pts[2][0] - axis_x) / scale * yaw_x_weight
    dev_mouth = abs(mouth_cx - axis_x) / scale * yaw_x_weight
    dev_chin = abs(pts[152][0] - axis_x) / scale * yaw_x_weight
    axis_dev = 0.30 * dev_nose + 0.15 * dev_phil + 0.25 * dev_mouth + 0.30 * dev_chin
    axis_peak = max(dev_nose, dev_phil, dev_mouth, dev_chin)
    axis_metric = 0.6 * axis_dev + 0.4 * axis_peak
    axis_penalty = min(14.0, max(0.0, axis_metric - 0.005) * 260.0)

    overall = (
        zone_scores["eyes"] * 0.34
        + zone_scores["brows"] * 0.18
        + zone_scores["nose_mouth"] * 0.22
        + zone_scores["contour"] * 0.26
    ) - axis_penalty
    if overall < 76.0:
        overall = 76.0 - (76.0 - overall) * 0.65
    overall = round(max(65.0, min(96.5, overall)), 1)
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

    frame_vals = [params[k] for k in ("Скулы", "Подбородок", "Пропорции") if k in params]
    frame_avg = sum(frame_vals) / len(frame_vals) if frame_vals else bone_avg

    if "Гармония" in params:
        if sym_penalty > 0.0:
            params["Гармония"] = round(max(1.0, params["Гармония"] - sym_penalty), 1)
        if frame_avg < 4.8 or bone_avg <= 4.7:
            harm_cap = min(core_avg + 0.15, frame_avg + 0.2)
        elif g == "f" and bone_avg <= 5.3:
            harm_cap = min(core_avg + 0.25, bone_avg + 0.35)
        elif bone_avg <= 5.3:
            harm_cap = min(core_avg + 0.25, bone_avg + 0.40)
        else:
            harm_cap = core_avg + 0.30
        if params["Гармония"] > harm_cap:
            params["Гармония"] = round(harm_cap, 1)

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
            nose_floor = round(min(nose_cap, max(4.4, harmony_ref - 0.5)), 1)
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
            lip_floor = round(min(lip_cap, max(4.4, harmony_ref - 0.5)), 1)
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
        if harmony_ref < 5.5:
            clean_skin_floor = round(min(6.4, max(5.2, harmony_ref + 0.4)), 1)
        elif g == "f":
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

    if frame_avg < 4.8 or bone_avg <= 4.7:
        final_raw = min(final_raw, core_avg + 0.2, frame_avg + 0.2)
    elif bone_avg <= 5.3:
        if g == "f":
            final_raw = min(final_raw, core_avg + 0.25, bone_avg + 0.4)
        else:
            final_raw = min(final_raw, core_avg + 0.25, bone_avg + 0.45)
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
    weights_map = {}
    for label, pattern, weight in cfg["profile_param_rules"]:
        weights_map[label] = weight
        m = re.search(
            rf"(?im)^[\s•\-]*(?:\d+[.)]\s*)?{pattern}[^0-9\n]*?(\d+(?:[.,]\d+)?)\s*(?:/\s*(?:10|8))?",
            raw,
        )
        if m:
            try:
                val = calibrate_single_score(float(m.group(1).replace(",", ".")))
                params[label] = val
            except ValueError:
                continue

    if len(params) < 4:
        return None, None, None, "", {}

    present_w_sum = sum(params[k] * weights_map.get(k, 0.15) for k in params)
    present_w_tot = sum(weights_map.get(k, 0.15) for k in params)
    fallback_val = round(present_w_sum / max(1e-6, present_w_tot), 1)
    for label, _, _ in cfg["profile_param_rules"]:
        if label not in params:
            params[label] = fallback_val

    core_keys = (
        ("Проекция подбородка", "Проекция максиллы", "Чёткость угла челюсти")
        if g == "m"
        else ("Проекция максиллы", "Профиль носа", "Баланс подбородка")
    )
    core_avg = sum(params[k] for k in core_keys) / float(len(core_keys))

    if "Гармония профиля" in params:
        prof_harm_cap = core_avg + 0.15 if core_avg < 4.8 else core_avg + 0.25
        if params["Гармония профиля"] > prof_harm_cap:
            params["Гармония профиля"] = round(prof_harm_cap, 1)

    w_sum = sum(params[label] * weight for label, _, weight in cfg["profile_param_rules"])
    w_tot = sum(weight for _, _, weight in cfg["profile_param_rules"])
    final_raw = w_sum / max(1e-6, w_tot)

    struct_vals = [v for k, v in params.items() if k != "Гармония профиля"]
    min_struct = min(struct_vals) if struct_vals else final_raw
    weak_cnt = sum(1 for v in struct_vals if v <= 5.5)
    low_struct_cnt = sum(1 for v in struct_vals if v <= 4.7)

    if core_avg < 4.8:
        final_raw = min(final_raw, core_avg + 0.15)
    elif final_raw > core_avg + 0.25:
        final_raw = core_avg + 0.25

    if low_struct_cnt >= 2 and final_raw > 4.9:
        final_raw = min(4.9, core_avg + 0.15)
    elif weak_cnt >= 2 and final_raw > 6.0:
        final_raw = min(6.3, 6.0 + (final_raw - 6.0) * 0.35)
    elif min_struct <= 5.4 and final_raw > 6.4:
        final_raw = min(6.7, 6.4 + (final_raw - 6.4) * 0.35)

    if final_raw > 8.5:
        final_raw = 8.5 + (final_raw - 8.5) * 0.35
    final_score = round(max(1.0, min(9.2, final_raw)), 1)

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
def safe_send_message(chat_id, text, **kwargs):
    try:
        return bot.send_message(chat_id, text, **kwargs)
    except Exception as e:
        log_error(f"safe_send_message({chat_id}): {e}")
        return None


def safe_edit_text(text, chat_id, message_id, **kwargs):
    try:
        return bot.edit_message_text(text, chat_id, message_id, **kwargs)
    except Exception as e:
        if "message is not modified" not in str(e).lower():
            log_error(f"safe_edit_text({chat_id}, {message_id}): {e}")
        return None


def send_or_edit_screen(chat_id, text, reply_markup=None, source_message=None, parse_mode="HTML"):
    if source_message is not None and getattr(source_message, "content_type", "") == "text":
        try:
            return bot.edit_message_text(
                text,
                chat_id,
                source_message.message_id,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
            )
        except Exception as e:
            if "message is not modified" in str(e).lower():
                return source_message
            log_error(f"send_or_edit_screen({chat_id}, {source_message.message_id}): {e}")
    return safe_send_message(chat_id, text, parse_mode=parse_mode, reply_markup=reply_markup)


def safe_delete_message(chat_id, message_id):
    try:
        bot.delete_message(chat_id, message_id)
    except Exception:
        pass


def safe_answer_cb(call_id, text="", show_alert=False):
    try:
        bot.answer_callback_query(call_id, text=text, show_alert=show_alert)
    except Exception:
        pass


def sanitize_command_text(text):
    if not text:
        return ""
    s = str(text)
    for ch in ("\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"):
        s = s.replace(ch, "")
    for sp in ("\u00a0", "\u202f", "\u2007", "\u2009", "\u200a", "\t", "\r"):
        s = s.replace(sp, " ")
    s = re.sub(r"[ ]{2,}", " ", s)
    return s.strip()


def split_long_html(text, limit=3900):
    if len(text) <= limit:
        return [text]
    chunks = []
    cur = ""
    for para in text.split("\n\n"):
        cand = (cur + "\n\n" + para) if cur else para
        if len(cand) <= limit:
            cur = cand
        else:
            if cur:
                chunks.append(cur)
            while len(para) > limit:
                chunks.append(para[:limit])
                para = para[limit:]
            cur = para
    if cur:
        chunks.append(cur)
    return chunks or [text[:limit]]


def check_user_required_subscriptions(user_id, bypass_staff=True):
    if bypass_staff and is_staff(user_id):
        return True, [], [], []
    channels = get_required_bonus_channels()
    if not channels:
        return True, [], [], []

    confirmed_ids = get_user_op_confirmed_ids(user_id)
    api_missing = []
    unverified_missing = []
    unverified_all_ids = []

    not_member_errors = (
        "user not found",
        "user_not_participant",
        "participant_id_invalid",
        "user_id_invalid",
    )

    for ch in channels:
        ch_id_str = str(ch["id"])
        if ch.get("link_only") or ch.get("api_chat_id") in (None, ""):
            unverified_all_ids.append(ch_id_str)
            if ch_id_str not in confirmed_ids:
                unverified_missing.append(ch)
            continue

        try:
            member = bot.get_chat_member(ch["api_chat_id"], user_id)
            st = getattr(member, "status", "")
            is_sub = st in ("member", "administrator", "creator") or (
                st == "restricted" and bool(getattr(member, "is_member", False))
            )
            if not is_sub:
                api_missing.append(ch)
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


def ensure_op_subscribed(chat_id, user_id):
    ok, api_missing, unverified_missing, _ = check_user_required_subscriptions(
        user_id, bypass_staff=True
    )
    if ok:
        return True
    t, kb = build_op_gate_screen(api_missing + unverified_missing, user_id=user_id)
    safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
    return False


def get_user_priority(user_id, pro_tier):
    if is_staff(user_id) or pro_tier == 2:
        return 0
    if pro_tier == 1:
        return 1
    if pro_tier == 3:
        return 2
    return 3


def format_pro_status_line(user_id, free_limit, pro_tier, pro_until):
    if pro_tier == 2:
        dl = get_user_pro_daily_limit(user_id, pro_tier)
        rem = get_pro_remaining_today(user_id, pro_tier)
        return f"💎 <b>PRO Навсегда</b> • сегодня: <b>{rem}/{dl}</b> | доп. сканов: <b>{free_limit}</b>"
    if pro_tier in (1, 3):
        dl = get_user_pro_daily_limit(user_id, pro_tier)
        rem = get_pro_remaining_today(user_id, pro_tier)
        tier_lbl = "✨ PRO (Неделя)" if pro_tier == 3 else "👑 PRO"
        until_s = format_datetime_from_ts(pro_until) if pro_until > 0 else "бессрочно"
        return (
            f"<b>{tier_lbl}</b> до <b>{until_s}</b> • сегодня: <b>{rem}/{dl}</b>"
            + (f" | доп. сканов: <b>{free_limit}</b>" if free_limit > 0 else "")
        )
    return f"⚡ Доступно сканов: <b>{free_limit}</b>"


def build_main_menu_kb(user_id):
    g = get_user_gender(user_id)
    scale_btn_lbl = "🔄 Шкала: 👩 Женская" if g == "f" else "🔄 Шкала: 👨 Мужская"
    kb = InlineKeyboardMarkup(row_width=2)
    kb.row(
        InlineKeyboardButton("📸 Анализ анфас", callback_data="menu:front"),
        InlineKeyboardButton("⚔️ Баттл 1 на 1", callback_data="menu:battle"),
    )
    kb.row(
        InlineKeyboardButton("📐 Профиль (PRO)", callback_data="menu:profile_scan"),
        InlineKeyboardButton("💎 Купить / PRO", callback_data="menu:buy"),
    )
    kb.row(InlineKeyboardButton(scale_btn_lbl, callback_data="toggle_g:home"))
    kb.row(
        InlineKeyboardButton("👤 Мой профиль", callback_data="menu:me"),
        InlineKeyboardButton("🤝 Бесплатный PRO", callback_data="menu:ref"),
    )
    kb.row(
        InlineKeyboardButton("🎁 Промокод", callback_data="menu:promo"),
        InlineKeyboardButton("📖 Шкала PSL", callback_data="menu:scale"),
    )
    if is_op_reward_available_for_user(user_id):
        rew_lbl = format_op_reward_label()
        kb.row(
            InlineKeyboardButton(
                f"📢 {rew_lbl} за подписку"[:60],
                callback_data="menu:channel_bonus",
            )
        )
    sup_url = get_support_url()
    if sup_url and is_valid_button_url(sup_url):
        kb.row(InlineKeyboardButton("💬 Поддержка", url=sup_url))
    if is_admin(user_id):
        kb.row(InlineKeyboardButton("👑 Админ-панель", callback_data="staff:home"))
    elif is_moderator(user_id):
        kb.row(InlineKeyboardButton("🛡 Панель модератора", callback_data="staff:home"))
    return kb


def build_front_prompt_screen(gender="m"):
    g = normalize_gender(gender)
    g_lbl = "👩 Женская" if g == "f" else "👨 Мужская"
    switch_lbl = "🔄 Сменить на 👨 Мужскую" if g == "f" else "🔄 Сменить на 👩 Женскую"
    text = (
        "<b>📸 Анализ лица анфас (500 точек)</b>\n\n"
        f"Текущая шкала: <b>{g_lbl} (1.0–10.0)</b>\n\n"
        "Отправь чёткое фото лица анфас (ровный свет, камера на уровне глаз, без очков и фильтров).\n\n"
        "<i>💡 Фото анфас можно отправлять в этот чат в любой момент — заходить в меню не обязательно.</i>"
    )
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton(switch_lbl, callback_data="toggle_g:front"))
    kb.add(InlineKeyboardButton("⬅️ Главное меню", callback_data="menu:home"))
    return text, kb


def build_profile_prompt_screen(gender="m"):
    g = normalize_gender(gender)
    g_lbl = "👩 Женская" if g == "f" else "👨 Мужская"
    switch_lbl = "🔄 Сменить на 👨 Мужскую" if g == "f" else "🔄 Сменить на 👩 Женскую"
    text = (
        "<b>📐 Боковой профиль PRO</b>\n\n"
        f"Текущая шкала: <b>{g_lbl} (1.0–10.0)</b>\n\n"
        "Отправь чёткое фото строго <b>сбоку (90°)</b>, голова ровно, без воротника, капюшона и волос на линии челюсти и шеи."
    )
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton(switch_lbl, callback_data="toggle_g:profile"))
    kb.add(InlineKeyboardButton("❌ Отмена", callback_data="menu:home"))
    return text, kb


def build_battle_prompt_screen(gender="m", has_first=False):
    g = normalize_gender(gender)
    g_lbl = "👩 Женская" if g == "f" else "👨 Мужская"
    switch_lbl = "🔄 Сменить на 👨 Мужскую" if g == "f" else "🔄 Сменить на 👩 Женскую"
    if has_first:
        step_line = "✅ <b>Фото №1 уже загружено!</b> Отправь <b>фото №2 (анфас)</b> для запуска баттла."
    else:
        step_line = "Отправь <b>2 фото анфас</b> (по очереди или сразу альбомом)."
    text = (
        "<b>⚔️ Баттл 1 на 1</b>\n\n"
        f"Текущая шкала: <b>{g_lbl} (1.0–10.0)</b>\n\n"
        f"{step_line}\n"
        f"Стоимость: <b>{BATTLE_SCAN_COST} скана</b> (при ошибке возвращаются)."
    )
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton(switch_lbl, callback_data="toggle_g:battle"))
    kb.add(InlineKeyboardButton("❌ Отмена", callback_data="menu:home"))
    return text, kb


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


def build_adult_confirm_kb():
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("✅ Мне уже есть 18 лет — продолжить", callback_data="adult:confirm"))
    return kb


def build_home_text(user_id):
    free_limit, pro_tier, pro_until, _ = get_user_access(user_id)
    gender = get_user_gender(user_id)
    g_label = "👩 Женская" if gender == "f" else "👨 Мужская"
    status_line = format_pro_status_line(user_id, free_limit, pro_tier, pro_until)
    return (
        "<b>ADONIS PSL — Биометрический анализ лица</b>\n\n"
        f"{status_line}\n"
        f"🎯 Активная шкала: <b>{g_label} (1.0–10.0)</b>\n\n"
        "<b>Что умеет бот:</b>\n"
        "• <b>Анализ анфас</b> — 500 точек, архетип и потенциал роста на шкале /10\n"
        "• <b>Баттл 1 на 1</b> — сравнение 2 фото по всем чертам с короной победителя\n"
        "• <b>Профиль и план роста (PRO)</b> — боковой профиль, подбор стрижки и план на 30 дней\n\n"
        "<i>Можешь сразу отправить фото анфас в чат или выбрать режим кнопками ниже 👇</i>"
    )


def send_main_menu(chat_id, user_id, source_message=None):
    text = build_home_text(user_id)
    kb = build_main_menu_kb(user_id)
    send_or_edit_screen(chat_id, text, reply_markup=kb, source_message=source_message)


def build_buy_screen(user_id, tab="pro"):
    active_tab = "packs" if tab == "packs" else "pro"
    promo_code, pct = get_user_active_discount(user_id)
    with _plans_lock:
        active_plans = list(PLANS.items())

    packs = [(pid, p) for pid, p in active_plans if p["type"] == "pack"]
    pros = [(pid, p) for pid, p in active_plans if p["type"] != "pack"]

    if active_tab == "pro" and not pros and packs:
        active_tab = "packs"
    elif active_tab == "packs" and not packs and pros:
        active_tab = "pro"

    lines = ["<b>💎 Магазин тарифов и сканов</b>\n"]
    if promo_code and pct > 0:
        lines.append(f"🎁 Активна скидка <b>-{pct}%</b> по промокоду <code>{html.escape(promo_code)}</code>!\n")

    if active_tab == "packs":
        lines.append("<b>⚡ Пакеты сканов (не сгорают):</b>")
        for pid, p in packs:
            pr = get_plan_pricing(pid, user_id=user_id)
            hit_txt = " 🔥 <b>ХИТ</b>" if pid in HIT_PLAN_IDS else ""
            if pct > 0:
                lines.append(
                    f"• <b>{html.escape(p['title'])}</b>{hit_txt} — <s>{pr['orig_stars']}⭐</s> <b>{pr['stars']}⭐</b> "
                    f"/ <s>{pr['orig_rub']}₽</s> <b>{pr['rub']}₽</b>"
                )
            else:
                lines.append(
                    f"• <b>{html.escape(p['title'])}</b>{hit_txt} — <b>{pr['stars']}⭐</b> / <b>{pr['rub']}₽</b>"
                )
        lines.append("\n<i>Сканы хранятся бессрочно и подходят для анфаса и баттлов 1 на 1.</i>")
    else:
        lines.append("<b>👑 Подписки PRO (профиль + план роста + приоритет):</b>")
        for pid, p in pros:
            pr = get_plan_pricing(pid, user_id=user_id)
            hit_txt = " 🔥 <b>ХИТ</b>" if pid in HIT_PLAN_IDS else ""
            dl = p.get("daily_limit") or (
                PRO_LIFE_DAILY_LIMIT
                if p["type"] == "pro_life"
                else (PRO7_DAILY_LIMIT if p["type"] == "pro7" else PRO30_DAILY_LIMIT)
            )
            if pct > 0:
                lines.append(
                    f"• <b>{html.escape(p['title'])}</b>{hit_txt} ({dl}/д) — "
                    f"<s>{pr['orig_stars']}⭐</s> <b>{pr['stars']}⭐</b> / "
                    f"<s>{pr['orig_rub']}₽</s> <b>{pr['rub']}₽</b>"
                )
            else:
                lines.append(
                    f"• <b>{html.escape(p['title'])}</b>{hit_txt} ({dl}/д) — "
                    f"<b>{pr['stars']}⭐</b> / <b>{pr['rub']}₽</b>"
                )
        lines.append("\n<i>PRO открывает анализ бокового профиля, план роста с подбором стрижки и приоритетную очередь.</i>")

    pay_methods = "⭐ Telegram Stars"
    if crypto_client.is_enabled():
        pay_methods += " или 🤖 @CryptoBot"
    lines.append(f"\n💳 Оплата: <b>{pay_methods}</b> — активация мгновенно.")

    kb = InlineKeyboardMarkup(row_width=2)
    pro_tab_lbl = "✅ 👑 Подписки PRO" if active_tab == "pro" else "👑 Подписки PRO"
    pack_tab_lbl = "✅ ⚡ Пакеты сканов" if active_tab == "packs" else "⚡ Пакеты сканов"
    kb.row(
        InlineKeyboardButton(pro_tab_lbl, callback_data="buy:tab:pro"),
        InlineKeyboardButton(pack_tab_lbl, callback_data="buy:tab:packs"),
    )

    shown_list = packs if active_tab == "packs" else pros
    for pid, p in shown_list:
        pr = get_plan_pricing(pid, user_id=user_id)
        hit_btn = " 🔥 ХИТ" if pid in HIT_PLAN_IDS else ""
        kb.row(
            InlineKeyboardButton(
                f"{p['title']}{hit_btn} — {pr['stars']}⭐ / {pr['rub']}₽",
                callback_data=f"buy:plan:{pid}",
            )
        )

    active_invs = get_active_crypto_invoices_for_user(user_id)
    if active_invs:
        kb.row(
            InlineKeyboardButton(
                f"🧾 Мои неоплаченные счета ({len(active_invs)})",
                callback_data="buy:my_invoices",
            )
        )

    kb.row(
        InlineKeyboardButton("🎁 Ввести промокод", callback_data="menu:promo"),
        InlineKeyboardButton("🤝 Бесплатный PRO", callback_data="menu:ref"),
    )
    kb.row(InlineKeyboardButton("⬅️ Главное меню", callback_data="menu:home"))
    return "\n".join(lines), kb


def build_ref_screen(user_id):
    _, _, refs_cnt, _, _, _, _, _ = get_user_profile_stats(user_id)
    pending_cnt = get_pending_referrals_count(user_id)
    bot_uname = get_bot_username() or "Adn_face_bot"
    ref_link = f"https://t.me/{bot_uname}?start=ref_{user_id}"

    next_goal = None
    for req_refs, pro_days in REF_MILESTONES:
        if refs_cnt < req_refs:
            next_goal = (req_refs, pro_days, req_refs - refs_cnt)
            break

    ladder_lines = []
    for req_refs, pro_days in REF_MILESTONES:
        mark = "✅" if refs_cnt >= req_refs else "▫️"
        ladder_lines.append(f"{mark} <b>{req_refs} друзей</b> → <b>PRO на {pro_days} дн.</b>")

    progress_txt = (
        f"🎯 До следующей награды (PRO на {next_goal[1]} дн.): осталось <b>{next_goal[2]}</b> активн. друзей."
        if next_goal
        else "🏆 Все ступени реферальной программы достигнуты!"
    )

    text = (
        "<b>🤝 Бесплатный PRO за приглашение друзей</b>\n\n"
        "Друг засчитывается автоматически <b>после его первого выполненного скана</b> в боте.\n\n"
        "<b>Лестница наград:</b>\n"
        + "\n".join(ladder_lines)
        + "\n\n"
        f"👥 Засчитано друзей: <b>{refs_cnt}</b>\n"
        f"⏳ Перешли по ссылке (ждут 1-го скана): <b>{pending_cnt}</b>\n"
        f"{progress_txt}\n\n"
        f"🔗 <b>Твоя ссылка:</b>\n<code>{html.escape(ref_link)}</code>"
    )

    share_msg = quote("Проверь свою внешность по 500 точкам и жёсткой шкале PSL 1.0–10.0 👇")
    share_url = f"https://t.me/share/url?url={quote(ref_link)}&text={share_msg}"
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("📤 Поделиться ссылкой с другом", url=share_url))
    kb.add(InlineKeyboardButton("⬅️ Главное меню", callback_data="menu:home"))
    return text, kb


def build_me_screen(user_id):
    free_limit, pro_tier, pro_until, _ = get_user_access(user_id)
    scans_cnt, best_sc, refs_cnt, _, _, _, last_sc, prev_sc = get_user_profile_stats(user_id)
    pending_refs = get_pending_referrals_count(user_id)
    gender = get_user_gender(user_id)
    g_label = "👩 Женская" if gender == "f" else "👨 Мужская"
    promo_code, pct = get_user_active_discount(user_id)
    source = get_user_pro_source(user_id)

    status_line = format_pro_status_line(user_id, free_limit, pro_tier, pro_until)
    delta_str = ""
    if last_sc > 0 and prev_sc > 0:
        d = round(last_sc - prev_sc, 1)
        if d > 0:
            delta_str = f" (<b>+{d:.1f}</b> к прошлому)"
        elif d < 0:
            delta_str = f" (<b>{d:.1f}</b> к прошлому)"

    lines = [
        "<b>👤 Мой профиль</b>\n",
        status_line,
    ]
    if pro_tier > 0 and source:
        lines.append(f"🏷 Источник PRO: <b>{html.escape(format_pro_source(source, pro_tier))}</b>")
    lines.append(f"🎯 Шкала: <b>{g_label} (1.0–10.0)</b>")
    lines.append(f"📊 Выполнено сканов: <b>{scans_cnt}</b>")
    if best_sc > 0:
        lines.append(f"🏆 Лучший балл: <b>{best_sc:.1f}/10</b> ({category_by_score(best_sc, gender=gender)})")
    if last_sc > 0:
        lines.append(f"🕒 Последний скан: <b>{last_sc:.1f}/10</b>{delta_str}")
    lines.append(f"🤝 Засчитано друзей: <b>{refs_cnt}</b> (ожидают 1-й скан: <b>{pending_refs}</b>)")
    if promo_code and pct > 0:
        lines.append(f"🎁 Активная скидка: <b>-{pct}%</b> (<code>{html.escape(promo_code)}</code>)")

    kb = InlineKeyboardMarkup(row_width=2)
    other_g = "f" if gender == "m" else "m"
    other_lbl = "🔄 Переключить на 👩 Женскую" if other_g == "f" else "🔄 Переключить на 👨 Мужскую"
    kb.row(InlineKeyboardButton(other_lbl, callback_data=f"setg:{other_g}"))
    kb.row(
        InlineKeyboardButton("💎 Купить / PRO", callback_data="menu:buy"),
        InlineKeyboardButton("🎁 Промокод", callback_data="menu:promo"),
    )
    sup_url = get_support_url()
    if sup_url and is_valid_button_url(sup_url):
        kb.row(InlineKeyboardButton("💬 Поддержка", url=sup_url))
    kb.row(InlineKeyboardButton("⬅️ Главное меню", callback_data="menu:home"))
    return "\n".join(lines), kb


def build_scale_screen(gender="m"):
    g = normalize_gender(gender)
    text = get_scale_html(g)
    kb = InlineKeyboardMarkup(row_width=2)
    kb.row(
        InlineKeyboardButton(
            "✅ 👨 Мужская" if g == "m" else "👨 Мужская",
            callback_data="scale:m",
        ),
        InlineKeyboardButton(
            "✅ 👩 Женская" if g == "f" else "👩 Женская",
            callback_data="scale:f",
        ),
    )
    kb.row(InlineKeyboardButton("⬅️ Главное меню", callback_data="menu:home"))
    return text, kb


def build_post_scan_kb(photo_hash, is_profile=False, viewer_is_staff=False):
    kb = InlineKeyboardMarkup(row_width=2)
    if not is_profile:
        kb.row(
            InlineKeyboardButton("📋 Подробный разбор", callback_data=f"detail:{photo_hash}"),
            InlineKeyboardButton("📈 План роста (PRO)", callback_data=f"growth:{photo_hash}"),
        )
        kb.row(
            InlineKeyboardButton("📐 Профиль (PRO)", callback_data=f"prof_card:{photo_hash}"),
            InlineKeyboardButton("📤 Карточка для друга", callback_data=f"share:{photo_hash}"),
        )
        kb.row(
            InlineKeyboardButton("⚔️ Баттл 1 на 1", callback_data="menu:battle"),
            InlineKeyboardButton("🏠 Меню", callback_data="menu:home"),
        )
    else:
        kb.row(InlineKeyboardButton("📋 Подробный разбор", callback_data=f"detail:{photo_hash}"))
        kb.row(
            InlineKeyboardButton("📸 Новый анфас", callback_data="menu:front"),
            InlineKeyboardButton("🏠 Меню", callback_data="menu:home"),
        )
    if viewer_is_staff:
        kb.row(InlineKeyboardButton("🔄 Переоценить без кэша", callback_data=f"rerate:{photo_hash}"))
    return kb


def build_no_scans_kb(user_id):
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("💎 Купить сканы / PRO", callback_data="menu:buy"))
    kb.add(InlineKeyboardButton("🤝 Получить PRO за друзей", callback_data="menu:ref"))
    if is_op_reward_available_for_user(user_id):
        rew_lbl = format_op_reward_label()
        kb.add(
            InlineKeyboardButton(
                f"📢 {rew_lbl} за подписку"[:60],
                callback_data="menu:channel_bonus",
            )
        )
    kb.add(InlineKeyboardButton("🎁 Ввести промокод", callback_data="menu:promo"))
    return kb


def build_front_result_caption(gender, metrics, delta=None, is_rerate=False):
    score = (metrics or {}).get("final_score")
    cat = (metrics or {}).get("category") or (category_by_score(score, gender=gender) if score is not None else "")
    arch = ((metrics or {}).get("archetype") or "").strip()
    pot = (metrics or {}).get("potential_score")
    pot_note = ((metrics or {}).get("potential_note") or "").strip()

    delta_txt = ""
    if delta is not None and abs(delta) >= 0.1:
        sign = "+" if delta > 0 else ""
        delta_txt = f" ({sign}{delta:.1f} к прошлому)"

    g_badge = "👩 Женская" if gender == "f" else "👨 Мужская"
    header = f"<b>ADONIS PSL • {g_badge} шкала</b>"
    if is_rerate:
        header += " <i>(переоценка без кэша)</i>"

    if score is None:
        return header

    lines = [
        header,
        f"Итог: <b>{float(score):.1f}/10 — {html.escape(cat)}</b>{delta_txt}",
    ]
    if arch:
        lines.append(f"🎭 Типаж: <b>{html.escape(arch)}</b>")
    if pot is not None and float(pot) >= float(score):
        p_diff = round(float(pot) - float(score), 1)
        pot_line = f"📈 Потенциал: <b>{float(pot):.1f}/10</b> (+{p_diff:.1f})"
        if pot_note:
            pot_line += f" — <i>{html.escape(pot_note)}</i>"
        lines.append(pot_line)

    return "\n".join(lines)


def notify_referrer_on_first_scan(user_id):
    try:
        referrer_id, milestone_text = credit_referral_on_first_scan(user_id)
        if not referrer_id:
            return
        _, _, refs_cnt, _, _, _, _, _ = get_user_profile_stats(referrer_id)
        msg = (
            "🤝 <b>Твой приглашённый друг выполнил первый скан!</b>\n"
            f"Всего засчитано друзей: <b>{refs_cnt}</b>."
        )
        if milestone_text:
            msg += f"\n\n{milestone_text}"
        safe_send_message(referrer_id, msg, parse_mode="HTML")
    except Exception as e:
        log_error(f"notify_referrer_on_first_scan({user_id}): {e}")


def run_front_analysis_core(processed_bytes, gender="m", source_file_id="", bypass_cache=False):
    g = normalize_gender(gender)
    photo_hash = make_photo_hash(processed_bytes, gender=g, is_profile=False)

    if not bypass_cache:
        cached = cache_get(photo_hash)
        if cached:
            scores_t, full_t, card_blob, card_fid, _, _, metrics_j, _ = cached
            metrics = deserialize_metrics(metrics_j) or extract_metrics_fallback(scores_t, gender=g)
            if not card_fid and not card_blob:
                geom = analyze_face_geometry(processed_bytes, gender=g)
                card_blob = render_result_card(
                    processed_bytes,
                    scores_t,
                    geom=geom,
                    gender=g,
                    bot_username=get_bot_username(),
                    params=(metrics or {}).get("params"),
                    final_score=(metrics or {}).get("final_score"),
                    category=(metrics or {}).get("category"),
                    verdict=(metrics or {}).get("verdict"),
                    archetype=(metrics or {}).get("archetype", ""),
                    potential_score=(metrics or {}).get("potential_score"),
                )
            return {
                "ok": True,
                "photo_hash": photo_hash,
                "scores_text": scores_t,
                "full_text": full_t,
                "card_bytes": card_blob,
                "card_file_id": card_fid,
                "metrics": metrics,
                "from_cache": True,
            }

    geom = analyze_face_geometry(processed_bytes, gender=g)
    q_ok, q_err = validate_front_photo_quality(processed_bytes, geom)
    if not q_ok:
        return {"ok": False, "error": q_err, "quality_fail": True}

    geom_block = format_geometry_for_prompt(geom) if geom else ""
    prompt = build_adult_prompt(geom_block, gender=g)

    raw_resp, err = call_gemini_vision(processed_bytes, prompt, temperature=0.0, max_tokens=2300)
    if err or not raw_resp:
        return {"ok": False, "error": err or "Сервер анализа временно перегружен."}

    if "===SPLIT===" in raw_resp:
        part1, part2 = raw_resp.split("===SPLIT===", 1)
    else:
        part1, part2 = raw_resp, ""

    if not geom:
        geom = extract_visual_geometry(part1, gender=g)

    (
        scores_text,
        final_score,
        category,
        verdict,
        params,
        archetype,
        potential_score,
        potential_note,
    ) = normalize_adult_scores(part1, full_text=part2, geom=geom, gender=g)
    if not scores_text or final_score is None:
        return {
            "ok": False,
            "error": "Не удалось распознать лицо анфас. Пришли чёткое фото без очков и перекрытий.",
        }

    full_text = _format_full_breakdown(part2, geom=geom)
    card_bytes = render_result_card(
        processed_bytes,
        scores_text,
        geom=geom,
        gender=g,
        bot_username=get_bot_username(),
        params=params,
        final_score=final_score,
        category=category,
        verdict=verdict,
        archetype=archetype,
        potential_score=potential_score,
    )
    metrics_json = serialize_metrics(
        gender=g,
        final_score=final_score,
        category=category,
        verdict=verdict,
        params_dict=params,
        symmetry_pct=(geom or {}).get("symmetry_pct"),
        face_shape=(geom or {}).get("face_shape", ""),
        archetype=archetype,
        potential_score=potential_score,
        potential_note=potential_note,
    )
    cache_put(
        photo_hash,
        scores_text,
        full_text,
        card_image=card_bytes,
        card_file_id="",
        metrics_json=metrics_json,
        source_file_id=source_file_id,
        reset_derived=bypass_cache,
    )
    return {
        "ok": True,
        "photo_hash": photo_hash,
        "scores_text": scores_text,
        "full_text": full_text,
        "card_bytes": card_bytes,
        "card_file_id": "",
        "metrics": deserialize_metrics(metrics_json),
        "from_cache": False,
    }


def run_profile_analysis_core(processed_bytes, gender="m", source_file_id="", bypass_cache=False):
    g = normalize_gender(gender)
    photo_hash = make_photo_hash(processed_bytes, gender=g, is_profile=True)

    if not bypass_cache:
        cached = cache_get(photo_hash)
        if cached:
            scores_t, full_t, card_blob, card_fid, _, _, metrics_j, _ = cached
            metrics = deserialize_metrics(metrics_j) or {}
            if not card_fid and not card_blob:
                card_blob = render_profile_card(
                    processed_bytes,
                    scores_t,
                    gender=g,
                    bot_username=get_bot_username(),
                    params=metrics.get("params"),
                    final_score=metrics.get("final_score"),
                    category=metrics.get("category"),
                    verdict=metrics.get("verdict"),
                )
            return {
                "ok": True,
                "photo_hash": photo_hash,
                "scores_text": scores_t,
                "full_text": full_t,
                "card_bytes": card_blob,
                "card_file_id": card_fid,
                "final_score": metrics.get("final_score"),
                "category": metrics.get("category"),
                "from_cache": True,
            }

    prompt = get_profile_prompt(g)
    raw_resp, err = call_gemini_vision(processed_bytes, prompt, temperature=0.0, max_tokens=1800)
    if err or not raw_resp:
        return {"ok": False, "error": err or "Сервер анализа временно перегружен."}

    if "NOT_PROFILE" in raw_resp.upper():
        return {
            "ok": False,
            "error": (
                "Фото не подходит для анализа бокового профиля: нужен чёткий поворот 80–90°, "
                "голова ровно, без перекрытия челюсти и шеи воротником, одеждой, волосами или руками. "
                "Пересними фото сбоку — скан возвращён на баланс."
            ),
        }

    if "===SPLIT===" in raw_resp:
        part1, part2 = raw_resp.split("===SPLIT===", 1)
    else:
        part1, part2 = raw_resp, ""

    scores_text, final_score, category, verdict, params = normalize_profile_scores(part1, gender=g)
    if not scores_text or final_score is None:
        return {
            "ok": False,
            "error": "Не удалось оценить боковой профиль. Пришли чёткое фото сбоку — скан возвращён.",
        }

    full_text = clean_ai_text(part2)
    card_bytes = render_profile_card(
        processed_bytes,
        scores_text,
        gender=g,
        bot_username=get_bot_username(),
        params=params,
        final_score=final_score,
        category=category,
        verdict=verdict,
    )
    metrics_json = serialize_metrics(
        gender=g,
        final_score=final_score,
        category=category,
        verdict=verdict,
        params_dict=params,
    )
    cache_put(
        photo_hash,
        scores_text,
        full_text,
        card_image=card_bytes,
        card_file_id="",
        metrics_json=metrics_json,
        source_file_id=source_file_id,
        reset_derived=bypass_cache,
    )
    return {
        "ok": True,
        "photo_hash": photo_hash,
        "scores_text": scores_text,
        "full_text": full_text,
        "card_bytes": card_bytes,
        "card_file_id": "",
        "final_score": final_score,
        "category": category,
        "from_cache": False,
    }


def _refund_task(task):
    if task.get("is_staff_free"):
        return
    uid = task["user_id"]
    if task["kind"] == "battle":
        refund_battle_scans(uid, task.get("used_pro", 0), task.get("used_extra", 0))
    else:
        if task.get("used_pro", 0) > 0:
            refund_pro_scan(uid, count=task["used_pro"])
        if task.get("used_extra", 0) > 0:
            refund_scan(uid, count=task["used_extra"])


def _process_front_task(task):
    chat_id = task["chat_id"]
    uid = task["user_id"]
    status_id = task["status_msg_id"]
    gender = task["gender"]

    try:
        raw_bytes = download_telegram_image_bytes(task["file_id"])
        proc_bytes, _ = preprocess_image_bytes(raw_bytes)
        res = run_front_analysis_core(proc_bytes, gender=gender, source_file_id=task["file_id"])
        if not res["ok"]:
            _refund_task(task)
            note = "Скан не списан (возвращён на баланс)." if res.get("quality_fail") else "Скан возвращён на баланс."
            if status_id:
                safe_edit_text(
                    f"⚠️ {html.escape(res['error'])}\n<i>{note}</i>",
                    chat_id,
                    status_id,
                    parse_mode="HTML",
                )
            return

        metrics = res.get("metrics") or {}
        score = metrics.get("final_score")
        delta = record_user_scan_stats(uid, score=score, scan_increment=1)
        notify_referrer_on_first_scan(uid)

        caption = build_front_result_caption(gender, metrics, delta=delta, is_rerate=False)
        kb = build_post_scan_kb(res["photo_hash"], is_profile=False, viewer_is_staff=is_staff(uid))

        sent = None
        if res.get("card_file_id"):
            try:
                sent = bot.send_photo(
                    chat_id,
                    res["card_file_id"],
                    caption=caption,
                    parse_mode="HTML",
                    reply_markup=kb,
                )
            except Exception:
                sent = None

        if sent is None:
            card_b = res.get("card_bytes")
            if not card_b:
                geom = analyze_face_geometry(proc_bytes, gender=gender)
                card_b = render_result_card(
                    proc_bytes,
                    res["scores_text"],
                    geom=geom,
                    gender=gender,
                    bot_username=get_bot_username(),
                    params=metrics.get("params"),
                    final_score=score,
                    category=metrics.get("category"),
                    verdict=metrics.get("verdict"),
                    archetype=metrics.get("archetype", ""),
                    potential_score=metrics.get("potential_score"),
                )
            with io.BytesIO(card_b) as bio:
                bio.name = "adonis_card.jpg"
                sent = bot.send_photo(
                    chat_id,
                    bio,
                    caption=caption,
                    parse_mode="HTML",
                    reply_markup=kb,
                )
            if sent and getattr(sent, "photo", None):
                cache_set_card_file_id(res["photo_hash"], sent.photo[-1].file_id)

        if status_id:
            safe_delete_message(chat_id, status_id)
    except Exception as e:
        log_error(f"_process_front_task({uid}): {e}")
        _refund_task(task)
        if status_id:
            safe_edit_text(
                "⚠️ Не удалось обработать фото. Попробуй отправить другое чёткое изображение.\n"
                "<i>Скан возвращён на баланс.</i>",
                chat_id,
                status_id,
                parse_mode="HTML",
            )


def _process_profile_task(task):
    chat_id = task["chat_id"]
    uid = task["user_id"]
    status_id = task["status_msg_id"]
    gender = task["gender"]

    try:
        raw_bytes = download_telegram_image_bytes(task["file_id"])
        proc_bytes, _ = preprocess_image_bytes(raw_bytes)
        res = run_profile_analysis_core(proc_bytes, gender=gender, source_file_id=task["file_id"])
        if not res["ok"]:
            _refund_task(task)
            if status_id:
                safe_edit_text(
                    f"⚠️ {html.escape(res['error'])}",
                    chat_id,
                    status_id,
                    parse_mode="HTML",
                )
            return

        record_user_scan_stats(uid, score=None, scan_increment=1)
        notify_referrer_on_first_scan(uid)

        score = res.get("final_score")
        cat = res.get("category") or ""
        g_badge = "👩 Женский" if gender == "f" else "👨 Мужской"
        caption = (
            f"<b>📐 Боковой профиль PRO • {g_badge}</b>\n"
            f"Итог профиля: <b>{float(score):.1f}/10 — {html.escape(cat)}</b>"
            if score is not None
            else "<b>📐 Анализ бокового профиля PRO</b>"
        )
        kb = build_post_scan_kb(res["photo_hash"], is_profile=True, viewer_is_staff=is_staff(uid))

        sent = None
        if res.get("card_file_id"):
            try:
                sent = bot.send_photo(
                    chat_id,
                    res["card_file_id"],
                    caption=caption,
                    parse_mode="HTML",
                    reply_markup=kb,
                )
            except Exception:
                sent = None

        if sent is None:
            with io.BytesIO(res["card_bytes"]) as bio:
                bio.name = "adonis_profile.jpg"
                sent = bot.send_photo(
                    chat_id,
                    bio,
                    caption=caption,
                    parse_mode="HTML",
                    reply_markup=kb,
                )
            if sent and getattr(sent, "photo", None):
                cache_set_card_file_id(res["photo_hash"], sent.photo[-1].file_id)

        if status_id:
            safe_delete_message(chat_id, status_id)
    except Exception as e:
        log_error(f"_process_profile_task({uid}): {e}")
        _refund_task(task)
        if status_id:
            safe_edit_text(
                "⚠️ Не удалось проанализировать профиль. Попробуй другое фото строго сбоку.\n"
                "<i>Скан возвращён на баланс.</i>",
                chat_id,
                status_id,
                parse_mode="HTML",
            )


def _process_battle_task(task):
    chat_id = task["chat_id"]
    uid = task["user_id"]
    status_id = task["status_msg_id"]
    gender = task["gender"]

    try:
        raw1 = download_telegram_image_bytes(task["file_id_1"])
        raw2 = download_telegram_image_bytes(task["file_id_2"])
        proc1, _ = preprocess_image_bytes(raw1)
        proc2, _ = preprocess_image_bytes(raw2)

        res1 = run_front_analysis_core(proc1, gender=gender, source_file_id=task["file_id_1"])
        if not res1["ok"]:
            _refund_task(task)
            if status_id:
                safe_edit_text(
                    f"⚠️ Ошибка на фото №1: {html.escape(res1['error'])}\n<i>Сканы возвращены на баланс.</i>",
                    chat_id,
                    status_id,
                    parse_mode="HTML",
                )
            return

        res2 = run_front_analysis_core(proc2, gender=gender, source_file_id=task["file_id_2"])
        if not res2["ok"]:
            _refund_task(task)
            if status_id:
                safe_edit_text(
                    f"⚠️ Ошибка на фото №2: {html.escape(res2['error'])}\n<i>Сканы возвращены на баланс.</i>",
                    chat_id,
                    status_id,
                    parse_mode="HTML",
                )
            return

        m1 = res1["metrics"]
        m2 = res2["metrics"]
        battle_data = compute_battle_result(m1, m2, gender=gender)
        card_bytes = render_battle_card(
            proc1,
            proc2,
            battle_data,
            m1,
            m2,
            bot_username=get_bot_username(),
            get_font_fn=get_font,
        )

        record_user_scan_stats(uid, score=None, scan_increment=BATTLE_SCAN_COST)
        notify_referrer_on_first_scan(uid)

        w = battle_data["winner"]
        if w == 1:
            verdict_line = f"🏆 Победил <b>Боец 1</b> (перевес +{battle_data['score_diff']:.1f})"
        elif w == 2:
            verdict_line = f"🏆 Победил <b>Боец 2</b> (перевес +{battle_data['score_diff']:.1f})"
        else:
            verdict_line = "🤝 <b>Ничья по итоговому баллу</b>"

        caption = (
            "<b>⚔️ Баттл 1 на 1 завершён</b>\n"
            f"Боец 1: <b>{battle_data['score1']:.1f}/10</b> ({html.escape(battle_data['cat1'])})\n"
            f"Боец 2: <b>{battle_data['score2']:.1f}/10</b> ({html.escape(battle_data['cat2'])})\n"
            f"Раунды: <b>{battle_data['wins1']} : {battle_data['wins2']}</b>\n"
            f"{verdict_line}"
        )
        kb = InlineKeyboardMarkup(row_width=2)
        kb.row(
            InlineKeyboardButton("⚔️ Новый баттл", callback_data="menu:battle"),
            InlineKeyboardButton("🏠 Меню", callback_data="menu:home"),
        )
        with io.BytesIO(card_bytes) as bio:
            bio.name = "adonis_battle.jpg"
            bot.send_photo(chat_id, bio, caption=caption, parse_mode="HTML", reply_markup=kb)

        if status_id:
            safe_delete_message(chat_id, status_id)
    except Exception as e:
        log_error(f"_process_battle_task({uid}): {e}")
        _refund_task(task)
        if status_id:
            safe_edit_text(
                "⚠️ Не удалось провести баттл. Попробуй отправить два других чётких фото анфас.\n"
                "<i>Сканы возвращены на баланс.</i>",
                chat_id,
                status_id,
                parse_mode="HTML",
            )


def _scan_worker_loop(worker_idx):
    while True:
        _, _, task = _scan_queue.get()
        try:
            kind = task.get("kind")
            if kind == "front":
                _process_front_task(task)
            elif kind == "profile":
                _process_profile_task(task)
            elif kind == "battle":
                _process_battle_task(task)
        except Exception as exc:
            log_error(f"[Worker-{worker_idx}] Неожиданная ошибка: {exc}")
        finally:
            release_user(task["user_id"])
            _scan_queue.task_done()
            gc.collect()


def enqueue_scan_task(task, priority):
    if _scan_queue.qsize() >= MAX_SCAN_QUEUE_SIZE:
        return False
    _scan_queue.put((int(priority), next(_scan_seq), task))
    return True


def _extract_image_file_id(message):
    if getattr(message, "photo", None):
        return message.photo[-1].file_id, None
    doc = getattr(message, "document", None)
    if doc:
        mime = (getattr(doc, "mime_type", "") or "").lower()
        fname = (getattr(doc, "file_name", "") or "").lower()
        if mime.startswith("image/") or fname.endswith((".jpg", ".jpeg", ".png", ".webp")):
            if getattr(doc, "file_size", 0) and doc.file_size > MAX_IMAGE_FILE_SIZE:
                return None, "Файл слишком большой (максимум 15 МБ)."
            return doc.file_id, None
    return None, "Пришли обычное изображение (JPG/PNG)."


def _consume_single_scan_or_reject(chat_id, user_id):
    free_limit, pro_tier, pro_until, _ = get_user_access(user_id)
    if is_staff(user_id):
        return True, pro_tier, 0, 0, True

    if pro_tier > 0:
        daily_lim = get_user_pro_daily_limit(user_id, pro_tier)
        if try_consume_pro_scan(user_id, daily_lim):
            return True, pro_tier, 1, 0, False
        if try_consume_extra_scan(user_id):
            return True, pro_tier, 0, 1, False
        safe_send_message(
            chat_id,
            f"⏳ Дневной PRO-лимит (<b>{daily_lim}/день</b>) на сегодня исчерпан, а доп. сканов нет.\n"
            "Лимит обновится завтра в 00:00 МСК — или докупи пакет сканов в /buy.",
            parse_mode="HTML",
            reply_markup=build_no_scans_kb(user_id),
        )
        return False, pro_tier, 0, 0, False

    if try_consume_scan(user_id):
        return True, 0, 0, 1, False

    safe_send_message(
        chat_id,
        "🔒 <b>На балансе нет доступных сканов.</b>\n\n"
        "Пополни баланс в <b>/buy</b>, введи промокод или пригласи 5 друзей для бесплатного PRO 👇",
        parse_mode="HTML",
        reply_markup=build_no_scans_kb(user_id),
    )
    return False, 0, 0, 0, False


def start_battle_job(chat_id, user_id, file_id_1, file_id_2, gender):
    free_limit, pro_tier, _, is_adult = get_user_access(user_id)
    if not is_adult and not is_staff(user_id):
        safe_send_message(
            chat_id,
            "⚠️ Подтверди, что тебе уже исполнилось 18 лет:",
            reply_markup=build_adult_confirm_kb(),
        )
        return

    if not ensure_op_subscribed(chat_id, user_id):
        return

    if not acquire_user(user_id):
        safe_send_message(chat_id, "⏳ Твой предыдущий запрос ещё обрабатывается. Подожди пару секунд.")
        return

    is_staff_free = is_staff(user_id)
    used_pro, used_extra = 0, 0
    if not is_staff_free:
        daily_lim = get_user_pro_daily_limit(user_id, pro_tier)
        ok, used_pro, used_extra = try_consume_battle_scans(
            user_id, pro_tier, daily_lim, cost=BATTLE_SCAN_COST
        )
        if not ok:
            release_user(user_id)
            safe_send_message(
                chat_id,
                f"🔒 Для <b>Баттла 1 на 1</b> нужно <b>{BATTLE_SCAN_COST} скана</b>.\n"
                "Пополни баланс в /buy или получи PRO за друзей 👇",
                parse_mode="HTML",
                reply_markup=build_no_scans_kb(user_id),
            )
            return

    priority = get_user_priority(user_id, pro_tier)
    q_len = _scan_queue.qsize()
    prio_lbl = "⚡ PRO-приоритет" if priority <= 2 else f"в очереди: {q_len + 1}"
    status_msg = safe_send_message(
        chat_id,
        f"⚔️ <b>Запускаю Баттл 1 на 1...</b> ({prio_lbl})\n"
        "Сверяю оба фото по 500 точкам и анатомии, подожди ~10–20 сек.",
        parse_mode="HTML",
    )
    task = {
        "kind": "battle",
        "chat_id": chat_id,
        "user_id": user_id,
        "file_id_1": file_id_1,
        "file_id_2": file_id_2,
        "gender": normalize_gender(gender),
        "status_msg_id": status_msg.message_id if status_msg else None,
        "used_pro": used_pro,
        "used_extra": used_extra,
        "is_staff_free": is_staff_free,
    }
    if not enqueue_scan_task(task, priority):
        _refund_task(task)
        release_user(user_id)
        if status_msg:
            safe_edit_text(
                "⚠️ Очередь переполнена, попробуй через минуту. Сканы возвращены.",
                chat_id,
                status_msg.message_id,
            )


def _flush_battle_album(media_group_id):
    time.sleep(1.15)
    with _battle_album_lock:
        entry = _battle_album_buf.pop(media_group_id, None)
    if not entry:
        return
    uid = entry["user_id"]
    chat_id = entry["chat_id"]
    files = entry["files"]
    gender = entry["gender"]

    if len(files) >= 2:
        clear_awaiting_battle(uid)
        start_battle_job(chat_id, uid, files[0], files[1], gender)
    elif len(files) == 1:
        set_awaiting_battle(uid, gender=gender, msg1=files[0])
        t, kb = build_battle_prompt_screen(gender, has_first=True)
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)


def on_crypto_invoice_paid(invoice_id, raw_item=None):
    paid_row = mark_crypto_invoice_paid(invoice_id)
    if not paid_row:
        return
    uid, plan_id, promo_code, rub_amount = paid_row
    plan = get_plan_any(plan_id)
    if not plan:
        return
    apply_plan_to_user(uid, plan_id)
    if promo_code:
        consume_discount_promo(uid, promo_code)

    safe_send_message(
        uid,
        f"✅ <b>Оплата через CryptoBot подтверждена!</b>\n\n"
        f"Тариф: <b>{html.escape(plan['title'])}</b> ({rub_amount} ₽)\n"
        "Доступ активирован автоматически. Можешь отправлять фото!",
        parse_mode="HTML",
        reply_markup=build_main_menu_kb(uid),
    )
    for adm in ADMIN_IDS:
        safe_send_message(
            adm,
            f"💰 <b>Оплата CryptoBot №{invoice_id}</b>\n"
            f"Юзер: <code>{uid}</code>\n"
            f"Тариф: <b>{html.escape(plan['title'])}</b> ({rub_amount} ₽)"
            + (f"\nПромокод: <code>{html.escape(promo_code)}</code>" if promo_code else ""),
            parse_mode="HTML",
        )


def on_crypto_invoice_expired(invoice_id):
    mark_crypto_invoice_status(invoice_id, "expired")


def send_stars_invoice_for_plan(chat_id, user_id, plan_id):
    plan = get_plan_any(plan_id)
    if not plan:
        safe_send_message(chat_id, "❌ Тариф не найден или отключён.")
        return
    pr = get_plan_pricing(plan_id, user_id=user_id)
    stars_price = pr["stars"]
    promo = pr["promo_code"]
    payload = f"plan:{plan_id}:{user_id}:{promo}"
    try:
        bot.send_invoice(
            chat_id=chat_id,
            title=plan["title"][:32],
            description=(plan.get("desc") or plan["title"])[:255],
            invoice_payload=payload,
            provider_token="",
            currency="XTR",
            prices=[LabeledPrice(label=plan["title"][:32], amount=int(stars_price))],
            start_parameter=f"buy_{plan_id}",
        )
    except Exception as e:
        log_error(f"send_stars_invoice_for_plan({user_id}, {plan_id}): {e}")
        safe_send_message(chat_id, "⚠️ Не удалось выставить счёт в Telegram Stars. Попробуй чуть позже.")


def send_crypto_invoice_for_plan(chat_id, user_id, plan_id):
    if not crypto_client.is_enabled():
        safe_send_message(chat_id, "⚠️ Оплата через CryptoBot временно отключена.")
        return
    plan = get_plan_any(plan_id)
    if not plan:
        safe_send_message(chat_id, "❌ Тариф не найден или отключён.")
        return

    pr = get_plan_pricing(plan_id, user_id=user_id)
    rub_amount = pr["rub"]
    promo = pr["promo_code"]
    bot_uname = get_bot_username()
    paid_url = f"https://t.me/{bot_uname}" if bot_uname else None

    inv, err = crypto_client.create_fiat_invoice(
        rub_amount=rub_amount,
        description=f"Adonis PSL: {plan['title']}",
        payload=f"plan:{plan_id}:{user_id}:{promo}",
        expires_in=CRYPTO_INVOICE_TTL,
        paid_btn_name="openBot" if paid_url else None,
        paid_btn_url=paid_url,
    )
    if err or not inv:
        safe_send_message(chat_id, f"⚠️ Не удалось создать счёт в CryptoBot: {html.escape(str(err))}")
        return

    exp_at = int(time.time()) + CRYPTO_INVOICE_TTL
    save_crypto_invoice(
        inv["invoice_id"],
        user_id,
        plan_id,
        promo,
        rub_amount,
        inv["pay_url"],
        exp_at,
    )

    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("💳 Перейти к оплате в @CryptoBot", url=inv["pay_url"]))
    kb.add(InlineKeyboardButton("🔄 Проверить оплату", callback_data=f"crypto:check:{inv['invoice_id']}"))
    kb.add(InlineKeyboardButton("❌ Отменить счёт", callback_data=f"crypto:cancel:{inv['invoice_id']}"))

    safe_send_message(
        chat_id,
        f"🤖 <b>Счёт CryptoBot №{inv['invoice_id']} создан</b>\n\n"
        f"Тариф: <b>{html.escape(plan['title'])}</b>\n"
        f"К оплате: <b>{rub_amount} ₽</b> (в USDT / TON / BTC по курсу)\n"
        + (f"Промокод: <code>{html.escape(promo)}</code> (-{pr['discount_pct']}%)\n" if promo else "")
        + "Счёт действует 30 минут. После оплаты доступ откроется автоматически (или нажми «Проверить оплату»).",
        parse_mode="HTML",
        reply_markup=kb,
    )


def build_staff_panel(user_id):
    is_adm = is_admin(user_id)
    role_title = "👑 Админ-панель (Владелец)" if is_adm else "🛡 Панель модератора"
    lines = [
        f"<b>{role_title}</b>\n",
        "Выбери раздел кнопкой ниже или используй быстрые команды через точку (<code>. помощь</code>).",
    ]
    kb = InlineKeyboardMarkup(row_width=2)
    kb.row(
        InlineKeyboardButton("📊 Статистика", callback_data="staff:stats"),
        InlineKeyboardButton("👑 Список PRO", callback_data="staff:pro:all"),
    )
    kb.row(
        InlineKeyboardButton("👥 Юзеры", callback_data="staff:users:1"),
        InlineKeyboardButton("📖 Все команды", callback_data="staff:help"),
    )
    if is_adm:
        kb.row(
            InlineKeyboardButton("💳 Тарифы", callback_data="staff:plans"),
            InlineKeyboardButton("🎁 Промокоды", callback_data="staff:promos"),
        )
        kb.row(
            InlineKeyboardButton("🤝 Спонсоры (ОП)", callback_data="staff:sponsors"),
            InlineKeyboardButton("🛡 Модераторы", callback_data="staff:mods"),
        )
        kb.row(
            InlineKeyboardButton("🤖 Модели ИИ", callback_data="staff:models"),
            InlineKeyboardButton("📢 Рассылка", callback_data="staff:broadcast"),
        )
        kb.row(
            InlineKeyboardButton("💾 Бэкап БД", callback_data="staff:backup"),
            InlineKeyboardButton("📥 Восстановить БД", callback_data="staff:restore"),
        )
        kb.row(InlineKeyboardButton("🗑 Очистить кэш", callback_data="staff:clearcache"))
    kb.row(InlineKeyboardButton("⬅️ Главное меню", callback_data="menu:home"))
    return "\n".join(lines), kb


def build_stats_text():
    today = get_today_str()
    now = int(time.time())
    with db_conn() as conn:
        c = conn.cursor()
        total_users = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        banned_users = c.execute("SELECT COUNT(*) FROM users WHERE COALESCE(is_banned, 0) = 1").fetchone()[0]
        new_today = c.execute("SELECT COUNT(*) FROM users WHERE date(created_at) = date('now')").fetchone()[0]
        new_7d = c.execute("SELECT COUNT(*) FROM users WHERE created_at >= datetime('now', '-7 days')").fetchone()[0]
        scanned_users = c.execute("SELECT COUNT(*) FROM users WHERE COALESCE(scans_count, 0) >= 1").fetchone()[0]
        paid_users = c.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT user_id FROM stars_payments
                UNION
                SELECT user_id FROM crypto_payments WHERE status = 'paid'
                UNION
                SELECT user_id FROM payment_requests WHERE status = 'approved'
            )
            """
        ).fetchone()[0]

        total_scans = c.execute("SELECT COALESCE(SUM(scans_count), 0) FROM users").fetchone()[0]
        today_scans_row = c.execute("SELECT scans FROM daily_stats WHERE day = ?", (today,)).fetchone()
        today_scans = today_scans_row[0] if today_scans_row else 0
        cache_cnt = c.execute("SELECT COUNT(*) FROM photo_cache").fetchone()[0]

        pro_rows = c.execute(
            """
            SELECT COALESCE(pro_tier, 0), LOWER(COALESCE(pro_source, ''))
            FROM users
            WHERE COALESCE(pro_tier, 0) = 2
               OR (COALESCE(pro_tier, 0) IN (1, 3) AND (COALESCE(pro_until, 0) = 0 OR pro_until > ?))
            """,
            (now,),
        ).fetchall()

        stars_sum, stars_cnt = c.execute(
            "SELECT COALESCE(SUM(amount), 0), COUNT(*) FROM stars_payments"
        ).fetchone()
        crypto_sum, crypto_cnt = c.execute(
            "SELECT COALESCE(SUM(rub_amount), 0), COUNT(*) FROM crypto_payments WHERE status = 'paid'"
        ).fetchone()

    src_counts = {
        "ref": 0,
        "promo": 0,
        "admin": 0,
        "paid_week": 0,
        "paid_month": 0,
        "paid_6m": 0,
        "paid_life": 0,
        "paid_other": 0,
    }
    for tier, src in pro_rows:
        if src == "ref":
            src_counts["ref"] += 1
        elif src == "promo":
            src_counts["promo"] += 1
        elif src == "admin":
            src_counts["admin"] += 1
        elif src == "pro7":
            src_counts["paid_week"] += 1
        elif src == "pro30":
            src_counts["paid_month"] += 1
        elif src == "pro180":
            src_counts["paid_6m"] += 1
        elif src == "pro_life":
            src_counts["paid_life"] += 1
        elif src:
            src_counts["paid_other"] += 1
        else:
            src_counts["admin"] += 1

    scan_conv = (scanned_users / float(total_users) * 100.0) if total_users > 0 else 0.0
    pay_conv = (paid_users / float(total_users) * 100.0) if total_users > 0 else 0.0

    mods_cnt = len(list_moderators_db())
    op_cnt = len(get_required_bonus_channels())
    models_s = ", ".join(get_active_models())
    return (
        "<b>📊 Статистика Adonis PSL Bot</b>\n\n"
        f"👥 Пользователей: <b>{total_users}</b> (в бане: {banned_users})\n"
        f"🆕 Новых сегодня / за 7 дн.: <b>+{new_today}</b> / <b>+{new_7d}</b>\n"
        f"🎯 Воронка: 1+ скан — <b>{scanned_users}</b> (<b>{scan_conv:.1f}%</b>) | купили — <b>{paid_users}</b> (<b>{pay_conv:.1f}%</b>)\n"
        f"🛡 Модераторов: <b>{mods_cnt}</b> | 🤝 Каналов ОП: <b>{op_cnt}</b>\n"
        f"📸 Сканов сегодня / всего: <b>{today_scans}</b> / <b>{total_scans}</b>\n"
        f"🗄 Кэш фото: <b>{cache_cnt} / {PHOTO_CACHE_LIMIT}</b>\n\n"
        f"👑 <b>Активных PRO: {len(pro_rows)}</b>\n"
        f"• Купленных: нед. <b>{src_counts['paid_week']}</b> | мес. <b>{src_counts['paid_month']}</b> | "
        f"6м <b>{src_counts['paid_6m']}</b> | ∞ <b>{src_counts['paid_life']}</b>"
        + (f" | проч. <b>{src_counts['paid_other']}</b>" if src_counts["paid_other"] else "")
        + "\n"
        f"• За друзей: <b>{src_counts['ref']}</b> | Промо: <b>{src_counts['promo']}</b> | Админ: <b>{src_counts['admin']}</b>\n\n"
        f"⭐ Выручка Stars: <b>{stars_sum} ⭐</b> ({stars_cnt} опл.)\n"
        f"🤖 Выручка CryptoBot: <b>{crypto_sum} ₽</b> ({crypto_cnt} опл.)\n"
        f"🧠 Модели ИИ: <code>{html.escape(models_s)}</code>\n"
        f"📐 MediaPipe 500pts: <b>{'активен' if is_mediapipe_available() else 'отключён'}</b>"
    )


def build_pro_list_screen(flt="all"):
    f_key = (flt or "all").strip().lower()
    alias_map = {
        "все": "all",
        "all": "all",
        "друзья": "ref",
        "реф": "ref",
        "ref": "ref",
        "неделя": "pro7",
        "pro7": "pro7",
        "месяц": "pro30",
        "pro30": "pro30",
        "6мес": "pro180",
        "pro180": "pro180",
        "навсегда": "pro_life",
        "pro_life": "pro_life",
        "купленные": "paid",
        "paid": "paid",
        "промо": "promo",
        "promo": "promo",
        "админ": "admin",
        "admin": "admin",
    }
    norm_f = alias_map.get(f_key, "all")
    now = int(time.time())

    with db_conn() as conn:
        c = conn.cursor()
        rows = c.execute(
            """
            SELECT user_id, COALESCE(username, ''), COALESCE(first_name, ''),
                   COALESCE(pro_tier, 0), COALESCE(pro_until, 0),
                   LOWER(COALESCE(pro_source, '')), COALESCE(referrals_count, 0)
            FROM users
            WHERE COALESCE(pro_tier, 0) = 2
               OR (COALESCE(pro_tier, 0) IN (1, 3) AND (COALESCE(pro_until, 0) = 0 OR pro_until > ?))
            ORDER BY pro_tier DESC, pro_until DESC
            """,
            (now,),
        ).fetchall()

    filtered = []
    for row in rows:
        src = row[5] or "admin"
        if norm_f == "all":
            filtered.append(row)
        elif norm_f == "paid":
            if src not in ("ref", "promo", "admin", "op_reward"):
                filtered.append(row)
        elif src == norm_f:
            filtered.append(row)

    lines = [f"<b>👑 Владельцы PRO (фильтр: {html.escape(norm_f)}) — всего {len(filtered)}</b>\n"]
    if not filtered:
        lines.append("<i>По этому фильтру активных PRO нет.</i>")
    else:
        for uid, uname, fname, tier, until_ts, src, refs in filtered[:40]:
            who = f"@{uname}" if uname else (fname or f"ID {uid}")
            exp_s = "∞" if tier == 2 else (format_date_from_ts(until_ts) if until_ts > 0 else "∞")
            src_lbl = format_pro_source(src, tier)
            ref_part = f" | 👥{refs}" if src == "ref" else ""
            lines.append(f"• <code>{uid}</code> {html.escape(who)} — {html.escape(src_lbl)} (до {exp_s}){ref_part}")
        if len(filtered) > 40:
            lines.append(f"\n<i>...и ещё {len(filtered) - 40}</i>")

    kb = InlineKeyboardMarkup(row_width=3)
    kb.row(
        InlineKeyboardButton("Все", callback_data="staff:pro:all"),
        InlineKeyboardButton("💳 Купл.", callback_data="staff:pro:paid"),
        InlineKeyboardButton("🤝 Друзья", callback_data="staff:pro:ref"),
    )
    kb.row(
        InlineKeyboardButton("Нед.", callback_data="staff:pro:pro7"),
        InlineKeyboardButton("Мес.", callback_data="staff:pro:pro30"),
        InlineKeyboardButton("∞ Навсегда", callback_data="staff:pro:pro_life"),
    )
    kb.row(
        InlineKeyboardButton("🎁 Промо", callback_data="staff:pro:promo"),
        InlineKeyboardButton("👑 Админ", callback_data="staff:pro:admin"),
        InlineKeyboardButton("⬅️ Панель", callback_data="staff:home"),
    )
    return "\n".join(lines), kb


def build_users_page_screen(page=1):
    page = max(1, int(page))
    per_page = 15
    offset = (page - 1) * per_page
    now = int(time.time())

    with db_conn() as conn:
        c = conn.cursor()
        total = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        rows = c.execute(
            """
            SELECT user_id, COALESCE(username, ''), COALESCE(first_name, ''),
                   free_limit, COALESCE(pro_tier, 0), COALESCE(pro_until, 0),
                   LOWER(COALESCE(pro_source, '')), COALESCE(scans_count, 0),
                   COALESCE(is_banned, 0)
            FROM users
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (per_page, offset),
        ).fetchall()

    total_pages = max(1, (total + per_page - 1) // per_page)
    short_tag = {
        "pro24h": "[сутки]",
        "pro7": "[нед.]",
        "pro14": "[14д]",
        "pro30": "[мес.]",
        "pro180": "[6м]",
        "pro_life": "[∞купл.]",
        "ref": "[друзья]",
        "promo": "[промо]",
        "op_reward": "[ОП]",
        "admin": "[адм.]",
    }
    lines = [f"<b>👥 Пользователи (стр. {page}/{total_pages}, всего {total})</b>\n"]
    for uid, uname, fname, flim, tier, until_ts, src, scans, banned in rows:
        who = f"@{uname}" if uname else (fname or "без имени")
        active_pro = tier == 2 or (tier in (1, 3) and (until_ts == 0 or until_ts > now))
        pro_mark = f" 👑{short_tag.get(src, f'[{src}]' if src else '[PRO]')}" if active_pro else ""
        ban_mark = " 🚫" if banned else ""
        mod_mark = " 🛡" if is_moderator(uid) else ""
        lines.append(f"• <code>{uid}</code> {html.escape(who)}{mod_mark}{pro_mark}{ban_mark} | ⚡{flim} | 📸{scans}")

    kb = InlineKeyboardMarkup(row_width=3)
    nav = []
    if page > 1:
        nav.append(InlineKeyboardButton("⬅️", callback_data=f"staff:users:{page - 1}"))
    nav.append(InlineKeyboardButton(f"{page}/{total_pages}", callback_data="staff:home"))
    if page < total_pages:
        nav.append(InlineKeyboardButton("➡️", callback_data=f"staff:users:{page + 1}"))
    kb.row(*nav)
    kb.row(InlineKeyboardButton("⬅️ В панель", callback_data="staff:home"))
    return "\n".join(lines), kb


def build_plans_admin_screen():
    all_p = get_all_plans_db()
    lines = ["<b>💳 Управление тарифами</b>\n"]
    for pid, p in all_p.items():
        st = "✅" if p["is_active"] else "⛔️"
        if p["type"] == "pack":
            info = f"{p['amount']} сканов"
        elif p["type"] == "pro_life":
            info = f"PRO ∞ ({p['daily_limit'] or PRO_LIFE_DAILY_LIMIT}/д)"
        elif p["type"] == "pro_hours":
            info = f"PRO {p['amount']}ч ({p['daily_limit'] or PRO30_DAILY_LIMIT}/д)"
        else:
            dl = p["daily_limit"] or (PRO7_DAILY_LIMIT if p["type"] == "pro7" else PRO30_DAILY_LIMIT)
            info = f"PRO {p['amount']}д ({dl}/д)"
        lines.append(
            f"{st} <code>{html.escape(pid)}</code> — <b>{html.escape(p['title'])}</b> "
            f"[{info}] → <b>{p['stars']}⭐ / {p['rub']}₽</b>"
        )

    lines.append(
        "\n<b>Команды (только владелец):</b>\n"
        "• <code>. добавить тариф id значение зв руб Название [лимит/д]</code>\n"
        "  <i>Примеры:</i>\n"
        "  <code>. добавить тариф pack30 30сканов 280 349 💥 30 сканов</code>\n"
        "  <code>. добавить тариф pro14 14д 280 349 ⚡ PRO 14 дней 12/д</code>\n"
        "  <code>. добавить тариф pro24h 24ч 80 99 🔥 PRO на сутки 10/д</code>\n"
        "• <code>. цена id зв руб</code> — сменить цену\n"
        "• <code>. тариф вкл id</code> / <code>. тариф выкл id</code>\n"
        "• <code>. удалить тариф id</code> / <code>. сбросить тарифы</code>"
    )
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("⬅️ В админ-панель", callback_data="staff:home"))
    return "\n".join(lines), kb


def build_mods_admin_screen():
    mods = list_moderators_db()
    lines = [f"<b>🛡 Модераторы бота ({len(mods)})</b>\n"]
    if not mods:
        lines.append("<i>Модераторы пока не назначены.</i>")
    else:
        for uid, uname, fname, created in mods:
            who = f"@{uname}" if uname else (fname or "без имени")
            lines.append(f"• <code>{uid}</code> {html.escape(who)} (с {str(created)[:10]})")

    lines.append(
        "\n<b>Права модератора:</b>\n"
        "• Статистика, список PRO, инфо о юзерах, список юзеров\n"
        "• Бан / разбан обычных юзеров, выдача и списание сканов (до 100) и срочного PRO (до 30 дн.)\n"
        "• <i>Нет доступа к тарифам, спонсорам, промокодам, моделям, рассылкам, бэкапам и владельцу.</i>\n\n"
        "<b>Команды:</b>\n"
        "• <code>. добавить модератора @user</code> (или ID)\n"
        "• <code>. снять модератора @user</code> (или <code>. забрать модератора @user</code>)"
    )
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("⬅️ В админ-панель", callback_data="staff:home"))
    return "\n".join(lines), kb


def build_sponsors_admin_screen():
    sponsors = get_all_sponsors_db()
    rew_cfg = get_op_reward_config()
    rew_lbl = format_op_reward_label(rew_cfg)
    lines = ["<b>🤝 Спонсоры и обязательная подписка (ОП)</b>\n"]
    lines.append("<i>Без подписки на основной канал и активных спонсоров пользователи не смогут делать сканы.</i>")
    lines.append(
        f"🎁 Награда за подписку на все каналы: <b>{html.escape(rew_lbl)}</b> (волна <b>№{rew_cfg['wave']}</b>)\n"
    )
    if _is_main_channel_configured():
        lines.append(f"📌 Основной канал (.env): <code>{html.escape(CHANNEL_ID)}</code>")
        if CHANNEL_URL:
            lines.append(f"   🔗 {html.escape(CHANNEL_URL)}")
    else:
        lines.append("📌 Основной канал (.env): <i>не задан</i>")
    lines.append("")

    if not sponsors:
        lines.append("<i>Дополнительных спонсоров пока нет.</i>")
    else:
        lines.append(f"<b>Спонсоры ({len(sponsors)}):</b>")
        for sp in sponsors:
            st = "✅" if sp["is_active"] else "⛔️"
            if sp.get("link_only"):
                mode_tag = "🔗 только ссылка"
            else:
                mode_tag = f"<code>{html.escape(sp['chat_id'])}</code>"
            lines.append(
                f"{st} <b>№{sp['id']}</b> — <b>{html.escape(sp['title'])}</b> ({mode_tag})\n"
                f"   🔗 <code>{html.escape(sp['url'])}</code>"
            )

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

    target_line = (
        f"<code>{html.escape(cid)}</code>\n🔗 <code>{html.escape(url)}</code>"
        if cid
        else f"🔗 <code>{html.escape(url)}</code>"
    )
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
        reward_note = (
            f"🎁 Награда за ОП осталась прежней: <b>{html.escape(format_op_reward_label(cur_cfg))}</b> "
            f"(волна №{cur_cfg['wave']})."
        )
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


def build_promos_admin_screen():
    rows = list_promocodes_db(limit=25)
    lines = ["<b>🎁 Промокоды</b>\n"]
    if not rows:
        lines.append("<i>Промокодов пока нет.</i>")
    else:
        for code, ptype, val, max_u, used_u, exp_at, is_act, extra in rows:
            st = "✅" if is_act else "⛔️"
            rew = format_promo_reward(ptype, val, extra)
            lim_s = f"{used_u}/{max_u}" if max_u > 0 else f"{used_u}/∞"
            exp_s = format_time_left(exp_at) if exp_at > 0 else "∞"
            lines.append(f"{st} <code>{html.escape(code)}</code> — {html.escape(rew)} | исп: {lim_s} | {exp_s}")

    lines.append(
        "\n<b>Команды создания и выдачи:</b>\n"
        "• <code>. создать промокод награда КОД [лимит] [срок]</code>\n"
        "  <i>Награды:</i> <code>20%</code>, <code>5сканов</code>, <code>30м</code>, <code>12ч</code>, "
        "<code>3д</code>, <code>1нед</code>, <code>2мес</code>, <code>навсегда</code>, <code>тариф:pro7</code>\n"
        "  <i>Пример:</i> <code>. создать промокод 12ч NIGHTPRO 50 2д</code>\n"
        "• <code>. выдать промокод @user КОД</code> — применить юзеру\n"
        "• <code>. забрать промокод @user [КОД]</code> — отозвать у юзера\n"
        "• <code>. удалить промокод КОД</code> — отключить"
    )
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("⬅️ В админ-панель", callback_data="staff:home"))
    return "\n".join(lines), kb


def build_staff_help_text(user_id):
    is_adm = is_admin(user_id)
    txt = (
        "<b>📖 Команды управления</b>\n\n"
        "<b>Доступно админам и модераторам:</b>\n"
        "• <code>. стата</code> — статистика и воронка конверсии\n"
        "• <code>. про [фильтр]</code> — список PRO (все / друзья / неделя / месяц / 6мес / навсегда / купленные / промо / админ)\n"
        "• <code>. инфо @user</code> — полная карточка пользователя\n"
        "• <code>. юзеры [страница]</code> — список пользователей\n"
        "• <code>. выдать @user 5</code> — выдать 5 сканов\n"
        "• <code>. забрать @user 5</code> / <code>. забрать сканы @user все</code> — забрать сканы\n"
        "• <code>. выдать про @user сутки</code> (<code>24ч</code>, <code>7д</code>, <code>на сутки</code>, для админа: <code>навсегда</code>)\n"
        "• <code>. забрать про @user [срок]</code> / <code>. снять про @user</code> — снять PRO или сократить срок\n"
        "• <code>. бан @user</code> / <code>. разбан @user</code>\n"
    )
    if is_adm:
        txt += (
            "\n<b>Только для владельца:</b>\n"
            "• <code>. выдать тариф @user pro24h</code> / <code>. забрать тариф @user pro24h</code>\n"
            "• <code>. выдать промокод @user КОД</code> / <code>. забрать промокод @user [КОД]</code>\n"
            "• <code>. забрать всё @user</code> — забрать все сканы, PRO и скидку разом\n"
            "• <code>. спонсоры</code> — список каналов ОП и кнопка добавления\n"
            "• <code>. добавить спонсора @channel [https://t.me/+ссылка] Название [+1]</code>\n"
            "• <code>. добавить спонсора https://t.me/+ссылка Название [+1]</code> — просто ссылка\n"
            "• <code>. награда оп 1|2|24ч|выкл</code> / <code>. новая волна оп</code>\n"
            "• <code>. спонсор вкл|выкл №</code> / <code>. удалить спонсора №</code>\n"
            "• <code>. тарифы</code> — управление тарифами\n"
            "• <code>. добавить тариф id знач зв руб Название [лимит/д]</code>\n"
            "• <code>. цена id зв руб</code> / <code>. тариф вкл|выкл id</code> / <code>. удалить тариф id</code>\n"
            "• <code>. модераторы</code> / <code>. добавить модератора @user</code> / <code>. снять модератора @user</code>\n"
            "• <code>. промокоды</code> / <code>. создать промокод награда КОД [лимит] [срок]</code>\n"
            "• <code>. удалить промокод КОД</code> — отключить промокод\n"
            "• <code>. очистить кэш</code> — сброс кэша фото\n"
            "• <code>. модель</code> — смена моделей Gemini\n"
            "• <code>. рассылка</code> — массовая рассылка\n"
            "• <code>. бэкап</code> / <code>. восстановить</code> — резервная копия БД"
        )
    return txt


def send_db_backup_to_chat(chat_id, caption_prefix="💾 Резервная копия БД"):
    b_path = None
    try:
        b_path, users_cnt, size_b = create_db_backup_file()
        size_kb = size_b / 1024.0
        with open(b_path, "rb") as f:
            bot.send_document(
                chat_id,
                f,
                caption=(
                    f"<b>{html.escape(caption_prefix)}</b>\n"
                    f"👥 Пользователей: <b>{users_cnt}</b>\n"
                    f"📦 Размер: <b>{size_kb:.1f} КБ</b>"
                ),
                parse_mode="HTML",
            )
    except Exception as e:
        log_error(f"send_db_backup_to_chat({chat_id}): {e}")
        safe_send_message(chat_id, f"⚠️ Ошибка создания бэкапа: {html.escape(str(e))}")
    finally:
        if b_path and os.path.isfile(b_path):
            try:
                os.remove(b_path)
            except OSError:
                pass


_NON_USER_CMD_TOKENS = {
    "на",
    "за",
    "у",
    "от",
    "с",
    "срок",
    "сроком",
    "минута",
    "минуту",
    "минут",
    "час",
    "часа",
    "часов",
    "сутки",
    "суток",
    "день",
    "дня",
    "дней",
    "неделя",
    "неделю",
    "недели",
    "недель",
    "месяц",
    "месяца",
    "месяцев",
    "полгода",
    "год",
    "года",
    "лет",
    "навсегда",
    "life",
    "forever",
    "pro_life",
    "prolife",
    "все",
    "всё",
    "all",
    "скан",
    "скана",
    "сканов",
    "сканы",
    "рейт",
    "рейта",
    "рейтов",
    "рейты",
    "про",
    "pro",
    "прем",
    "тариф",
    "промокод",
    "промо",
}


def _extract_target_and_args(tokens, reply_message=None):
    toks = [t.strip() for t in (tokens or []) if t and t.strip()]
    explicit_miss = ""

    for idx, tok in enumerate(toks):
        low = tok.lower()
        is_explicit = (
            tok.startswith("@")
            or (tok.isdigit() and len(tok) >= 5)
            or low.startswith(("https://t.me/", "http://t.me/", "t.me/", "https://telegram.me/", "http://telegram.me/", "telegram.me/"))
        )
        if is_explicit:
            tid = resolve_target_user(tok)
            if tid:
                return tid, toks[:idx] + toks[idx + 1 :], tok
            if not explicit_miss:
                explicit_miss = tok

    for idx, tok in enumerate(toks):
        low = tok.lower()
        if tok.isdigit() or low in _NON_USER_CMD_TOKENS:
            continue
        if parse_promo_duration_token(tok) is not None:
            continue
        if get_plan_any(tok) is not None:
            continue
        tid = resolve_target_user(tok)
        if tid:
            return tid, toks[:idx] + toks[idx + 1 :], tok

    if reply_message and getattr(reply_message, "from_user", None):
        r_user = reply_message.from_user
        if not getattr(r_user, "is_bot", False):
            return int(r_user.id), toks, str(r_user.id)

    return None, toks, explicit_miss


def _format_user_not_found_msg(raw_candidate):
    if raw_candidate:
        return (
            f"❌ Пользователь <code>{html.escape(raw_candidate)}</code> не найден в базе "
            "(он должен хотя бы раз нажать /start, либо укажи его числовой ID)."
        )
    return "❌ Не указан пользователь. Укажи <code>@username</code> или числовой ID."


def _parse_scans_amount_from_tokens(tokens):
    cleaned = [t.strip().lower() for t in (tokens or []) if t and t.strip()]
    if not cleaned:
        return None, False
    if any(t in ("все", "всё", "all", "весь", "полностью") for t in cleaned):
        return None, True
    for tok in cleaned:
        t = tok.lstrip("+")
        if t.isdigit():
            val = int(t)
            return (val, False) if val > 0 else (None, False)
        m = re.fullmatch(r"(\d{1,5})(?:скан(?:а|ов|ы)?|рейт(?:а|ов|ы)?|scans?|rates?|s)", t)
        if m:
            val = int(m.group(1))
            return (val, False) if val > 0 else (None, False)
    return None, False


def handle_dot_staff_command(message):
    uid = message.from_user.id
    chat_id = message.chat.id
    reply_msg = getattr(message, "reply_to_message", None)
    if not is_staff(uid):
        return False

    raw = sanitize_command_text(message.text or "")
    if not raw.startswith("."):
        return False
    body = sanitize_command_text(raw[1:])
    if not body:
        return False

    low = body.lower()
    is_adm = is_admin(uid)

    if low in ("помощь", "help", "команды"):
        safe_send_message(chat_id, build_staff_help_text(uid), parse_mode="HTML")
        return True

    if low in ("панель", "админ", "panel"):
        t, kb = build_staff_panel(uid)
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if low in ("стата", "статистика", "stats"):
        safe_send_message(chat_id, build_stats_text(), parse_mode="HTML")
        return True

    if low == "про" or low.startswith("про "):
        flt = body[3:].strip() if len(body) > 3 else "all"
        t, kb = build_pro_list_screen(flt)
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if low == "юзеры" or low.startswith("юзеры "):
        arg = body[5:].strip() if len(body) > 5 else "1"
        pg = int(arg) if arg.isdigit() else 1
        t, kb = build_users_page_screen(pg)
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if low.startswith("инфо "):
        target_raw = body[5:].strip()
        tid = resolve_target_user(target_raw)
        if not tid:
            safe_send_message(chat_id, "❌ Пользователь не найден.")
            return True
        flim, ptier, puntil, is_ad = get_user_access(tid)
        scans, best_s, refs, uname, fname, banned, last_s, _ = get_user_profile_stats(tid)
        pend = get_pending_referrals_count(tid)
        psrc = get_user_pro_source(tid)
        role = "👑 Владелец" if is_admin(tid) else ("🛡 Модератор" if is_moderator(tid) else "👤 Пользователь")
        safe_send_message(
            chat_id,
            f"<b>👤 Карточка пользователя</b>\n\n"
            f"ID: <code>{tid}</code>\n"
            f"Имя: <b>{html.escape(fname or '—')}</b> (@{html.escape(uname or 'нет')})\n"
            f"Роль: <b>{role}</b> | Бан: <b>{'ДА' if banned else 'нет'}</b> | 18+: <b>{'да' if is_ad else 'нет'}</b>\n"
            f"{format_pro_status_line(tid, flim, ptier, puntil)}\n"
            + (f"Источник PRO: <b>{html.escape(format_pro_source(psrc, ptier))}</b>\n" if ptier > 0 else "")
            + f"Сканов всего: <b>{scans}</b> | Лучший: <b>{best_s:.1f}/10</b> | Последний: <b>{last_s:.1f}/10</b>\n"
            f"Рефералы: <b>{refs}</b> (ждут 1-й скан: <b>{pend}</b>)",
            parse_mode="HTML",
        )
        return True

    if low.startswith("бан "):
        tid = resolve_target_user(body[4:].strip())
        if not tid:
            safe_send_message(chat_id, "❌ Пользователь не найден.")
            return True
        if is_admin(tid) or (not is_adm and is_moderator(tid)):
            safe_send_message(chat_id, "⛔️ Нельзя забанить администратора или модератора.")
            return True
        ensure_user(tid)
        with db_conn() as conn:
            conn.cursor().execute("UPDATE users SET is_banned = 1 WHERE user_id = ?", (tid,))
        safe_send_message(chat_id, f"🚫 Пользователь <code>{tid}</code> забанен.", parse_mode="HTML")
        return True

    if low.startswith("разбан "):
        tid = resolve_target_user(body[7:].strip())
        if not tid:
            safe_send_message(chat_id, "❌ Пользователь не найден.")
            return True
        with db_conn() as conn:
            conn.cursor().execute("UPDATE users SET is_banned = 0 WHERE user_id = ?", (tid,))
        safe_send_message(chat_id, f"✅ Пользователь <code>{tid}</code> разбанен.", parse_mode="HTML")
        return True

    if low.startswith(("снять модератора ", "забрать модератора ")):
        if not is_adm:
            safe_send_message(chat_id, "⛔️ Эта команда доступна только владельцу.")
            return True
        tid, _, raw_c = _extract_target_and_args(body.split()[2:], reply_message=reply_msg)
        if not tid:
            safe_send_message(chat_id, _format_user_not_found_msg(raw_c), parse_mode="HTML")
            return True
        removed = remove_moderator_db(tid)
        if removed:
            safe_send_message(tid, "ℹ️ Твои права модератора сняты.")
            safe_send_message(chat_id, f"✅ Модератор <code>{tid}</code> снят.", parse_mode="HTML")
        else:
            safe_send_message(chat_id, "ℹ️ Этот пользователь не был модератором.")
        return True

    if low.startswith(("снять промокод ", "забрать промокод ")):
        if not is_adm:
            safe_send_message(chat_id, "⛔️ Эта команда доступна только владельцу.")
            return True
        tid, rest, raw_c = _extract_target_and_args(body.split()[2:], reply_message=reply_msg)
        if not tid:
            safe_send_message(chat_id, _format_user_not_found_msg(raw_c), parse_mode="HTML")
            return True
        code = rest[0].strip().upper() if rest else None
        ok, res_msg = revoke_promocode_from_user(tid, code)
        if ok:
            safe_send_message(chat_id, f"✅ Пользователь <code>{tid}</code>: {res_msg}", parse_mode="HTML")
            safe_send_message(tid, f"ℹ️ Администратор отозвал промокод: {res_msg}", parse_mode="HTML")
        else:
            safe_send_message(chat_id, f"⚠️ {res_msg}", parse_mode="HTML")
        return True

    if low.startswith(("снять тариф ", "забрать тариф ")):
        if not is_adm:
            safe_send_message(chat_id, "⛔️ Эта команда доступна только владельцу.")
            return True
        tid, rest, raw_c = _extract_target_and_args(body.split()[2:], reply_message=reply_msg)
        if not tid:
            safe_send_message(chat_id, _format_user_not_found_msg(raw_c), parse_mode="HTML")
            return True
        if not rest:
            safe_send_message(chat_id, "Формат: <code>. забрать тариф @user pro24h</code>", parse_mode="HTML")
            return True
        pid = rest[0].strip().lower()
        plan = get_plan_any(pid)
        if not plan:
            safe_send_message(chat_id, f"❌ Тариф <code>{html.escape(pid)}</code> не найден.", parse_mode="HTML")
            return True
        _, desc = revoke_plan_from_user(tid, pid)
        safe_send_message(
            chat_id,
            f"✅ Тариф <b>{html.escape(plan['title'])}</b> отозван у <code>{tid}</code> ({html.escape(desc)}).",
            parse_mode="HTML",
        )
        safe_send_message(
            tid,
            f"ℹ️ Администратор отозвал тариф <b>{html.escape(plan['title'])}</b> ({html.escape(desc)}).",
            parse_mode="HTML",
        )
        return True

    if low.startswith(("снять про ", "забрать про ")):
        tid, rest, raw_c = _extract_target_and_args(body.split()[2:], reply_message=reply_msg)
        if not tid:
            safe_send_message(chat_id, _format_user_not_found_msg(raw_c), parse_mode="HTML")
            return True
        if (is_admin(tid) or is_moderator(tid)) and not is_adm:
            safe_send_message(chat_id, "⛔️ Нельзя менять статус владельца или другого модератора.")
            return True

        dur_sec = None
        if rest:
            low_rest = [t.lower() for t in rest]
            if not any(t in ("все", "всё", "all", "полностью", "навсегда", "life", "forever") for t in low_rest):
                parsed_sec, is_forever = parse_duration_from_tokens(rest)
                if not is_forever:
                    if not parsed_sec:
                        safe_send_message(
                            chat_id,
                            "⚠️ Неверный срок для списания PRO. Примеры: <code>. снять про @user</code>, "
                            "<code>. забрать про @user сутки</code>, <code>. забрать про @user 7д</code>.",
                            parse_mode="HTML",
                        )
                        return True
                    dur_sec = parsed_sec

        st, new_until = revoke_pro_from_user(tid, duration_sec=dur_sec)
        if st == "none":
            safe_send_message(chat_id, f"ℹ️ У пользователя <code>{tid}</code> нет активного PRO.", parse_mode="HTML")
        elif st == "reduced":
            safe_send_message(
                chat_id,
                f"✅ Срок PRO у <code>{tid}</code> сокращён на <b>{format_duration_human(dur_sec)}</b> "
                f"(новый срок: до <b>{format_datetime_from_ts(new_until)}</b>).",
                parse_mode="HTML",
            )
            safe_send_message(
                tid,
                f"ℹ️ Администратор сократил срок твоей PRO-подписки на <b>{format_duration_human(dur_sec)}</b> "
                f"(действует до <b>{format_datetime_from_ts(new_until)}</b>).",
                parse_mode="HTML",
            )
        else:
            safe_send_message(chat_id, f"✅ PRO полностью снят у пользователя <code>{tid}</code>.", parse_mode="HTML")
            safe_send_message(tid, "ℹ️ Администратор снял твою PRO-подписку.", parse_mode="HTML")
        return True

    if low.startswith(("забрать всё ", "забрать все ", "снять всё ", "снять все ")):
        if not is_adm:
            safe_send_message(chat_id, "⛔️ Полный отзыв доступа доступен только владельцу.")
            return True
        tid, _, raw_c = _extract_target_and_args(body.split()[2:], reply_message=reply_msg)
        if not tid:
            safe_send_message(chat_id, _format_user_not_found_msg(raw_c), parse_mode="HTML")
            return True
        rem_scans, pro_removed, old_promo = revoke_all_from_user(tid)
        details = [f"сканов списано: <b>{rem_scans}</b>"]
        if pro_removed:
            details.append("PRO: <b>снят</b>")
        if old_promo:
            details.append(f"промокод <code>{html.escape(old_promo)}</code>: <b>снят</b>")
        safe_send_message(
            chat_id,
            f"✅ У пользователя <code>{tid}</code> всё отозвано ({', '.join(details)}).",
            parse_mode="HTML",
        )
        safe_send_message(
            tid,
            "ℹ️ Администратор обнулил выданный доступ и баланс сканов на твоём аккаунте.",
            parse_mode="HTML",
        )
        return True

    if low.startswith(("забрать сканы ", "снять сканы ", "забрать ", "снять ")):
        parts = body.split()
        is_explicit_scans = len(parts) >= 2 and parts[1].lower() in ("сканы", "сканов", "скан", "рейты", "рейтов")
        arg_tokens = parts[2:] if is_explicit_scans else parts[1:]
        tid, rest, raw_c = _extract_target_and_args(arg_tokens, reply_message=reply_msg)
        if not tid:
            safe_send_message(
                chat_id,
                _format_user_not_found_msg(raw_c)
                + "\nФормат: <code>. забрать @user 5</code> или <code>. забрать @user все</code>",
                parse_mode="HTML",
            )
            return True
        if (is_admin(tid) or is_moderator(tid)) and not is_adm:
            safe_send_message(chat_id, "⛔️ Нельзя списывать сканы у владельца или другого модератора.")
            return True

        amt, take_all = _parse_scans_amount_from_tokens(rest)
        if not take_all and amt is None:
            safe_send_message(
                chat_id,
                "Формат: <code>. забрать @user 5</code> или <code>. забрать @user все</code>",
                parse_mode="HTML",
            )
            return True
        if not is_adm and (take_all or amt > 100):
            safe_send_message(chat_id, "⛔️ Модератор может списать максимум 100 сканов за раз (обнулить всё — только владелец).")
            return True

        removed, new_lim = revoke_scans_from_user(tid, amount=None if take_all else amt)
        safe_send_message(
            chat_id,
            f"✅ Списано <b>-{removed} сканов</b> у пользователя <code>{tid}</code> (остаток: <b>{new_lim}</b>).",
            parse_mode="HTML",
        )
        if removed > 0:
            safe_send_message(
                tid,
                f"ℹ️ Администратор списал <b>{removed} сканов</b> с твоего баланса (остаток: <b>{new_lim}</b>).",
                parse_mode="HTML",
            )
        return True

    if low.startswith("выдать промокод "):
        if not is_adm:
            safe_send_message(chat_id, "⛔️ Эта команда доступна только владельцу.")
            return True
        tid, rest, raw_c = _extract_target_and_args(body.split()[2:], reply_message=reply_msg)
        if not tid:
            safe_send_message(chat_id, _format_user_not_found_msg(raw_c), parse_mode="HTML")
            return True
        if not rest:
            safe_send_message(chat_id, "Формат: <code>. выдать промокод @user КОД</code>", parse_mode="HTML")
            return True
        code = rest[0].strip().upper()
        ok, _, res_msg = activate_promocode_for_user(tid, code)
        if ok:
            safe_send_message(tid, res_msg, parse_mode="HTML")
            safe_send_message(
                chat_id,
                f"✅ Промокод <code>{html.escape(code)}</code> применён пользователю <code>{tid}</code>.",
                parse_mode="HTML",
            )
        else:
            safe_send_message(chat_id, f"⚠️ Не удалось выдать: {res_msg}", parse_mode="HTML")
        return True

    if low.startswith("выдать тариф "):
        if not is_adm:
            safe_send_message(chat_id, "⛔️ Эта команда доступна только владельцу.")
            return True
        tid, rest, raw_c = _extract_target_and_args(body.split()[2:], reply_message=reply_msg)
        if not tid:
            safe_send_message(chat_id, _format_user_not_found_msg(raw_c), parse_mode="HTML")
            return True
        if not rest:
            safe_send_message(chat_id, "Формат: <code>. выдать тариф @user pro24h</code>", parse_mode="HTML")
            return True
        pid = rest[0].strip().lower()
        plan = get_plan_any(pid)
        if not plan:
            safe_send_message(chat_id, f"❌ Тариф <code>{html.escape(pid)}</code> не найден.", parse_mode="HTML")
            return True
        apply_plan_to_user(tid, pid)
        safe_send_message(
            tid,
            f"🎁 Администратор активировал тебе тариф: <b>{html.escape(plan['title'])}</b>!",
            parse_mode="HTML",
        )
        safe_send_message(
            chat_id,
            f"✅ Тариф <b>{html.escape(plan['title'])}</b> (<code>{html.escape(pid)}</code>) выдан пользователю <code>{tid}</code>.",
            parse_mode="HTML",
        )
        return True

    if low.startswith("выдать про "):
        tid, rest, raw_c = _extract_target_and_args(body.split()[2:], reply_message=reply_msg)
        if not tid:
            safe_send_message(
                chat_id,
                _format_user_not_found_msg(raw_c)
                + "\nПримеры: <code>. выдать про @user сутки</code>, <code>. выдать про на сутки @user</code>, <code>. выдать про @user 7д</code>",
                parse_mode="HTML",
            )
            return True

        if not rest:
            dur_sec, is_forever = 30 * 86400, False
        else:
            dur_sec, is_forever = parse_duration_from_tokens(rest)

        if is_forever:
            if not is_adm:
                safe_send_message(chat_id, "⛔️ Выдавать PRO Навсегда может только владелец.")
                return True
            ensure_user(tid)
            with db_conn() as conn:
                conn.cursor().execute(
                    "UPDATE users SET is_premium = 1, pro_tier = 2, pro_until = 0, pro_source = 'admin', pro_daily_limit = 0, pro_reminded_until = 0, daily_used = 0, daily_reset_date = '' WHERE user_id = ?",
                    (tid,),
                )
            safe_send_message(tid, "💎 Администратор выдал тебе <b>PRO Навсегда</b>!", parse_mode="HTML")
            safe_send_message(chat_id, f"✅ Выдан <b>PRO Навсегда</b> пользователю <code>{tid}</code>.", parse_mode="HTML")
            return True

        if not dur_sec:
            safe_send_message(
                chat_id,
                "⚠️ Неверный срок. Примеры: <code>сутки</code>, <code>на сутки</code>, <code>24ч</code>, "
                "<code>30м</code>, <code>7д</code>, <code>1мес</code>, <code>навсегда</code>.",
                parse_mode="HTML",
            )
            return True
        if not is_adm and dur_sec > 30 * 86400:
            safe_send_message(chat_id, "⛔️ Модератор может выдавать PRO максимум на 30 дней.")
            return True

        granted, new_until = grant_pro_seconds_to_user(tid, dur_sec, source="admin", tier=1)
        if not granted:
            safe_send_message(chat_id, "ℹ️ У пользователя уже активен PRO Навсегда.")
            return True
        safe_send_message(
            tid,
            f"👑 Тебе выдан <b>PRO на {format_duration_human(dur_sec)}</b> (до {format_datetime_from_ts(new_until)})!",
            parse_mode="HTML",
        )
        safe_send_message(
            chat_id,
            f"✅ Выдан PRO на <b>{format_duration_human(dur_sec)}</b> юзеру <code>{tid}</code> (до {format_datetime_from_ts(new_until)}).",
            parse_mode="HTML",
        )
        return True

    if low.startswith(("выдать сканы ", "выдать ")):
        parts = body.split()
        is_explicit_scans = len(parts) >= 2 and parts[1].lower() in ("сканы", "сканов", "скан", "рейты", "рейтов")
        arg_tokens = parts[2:] if is_explicit_scans else parts[1:]
        tid, rest, raw_c = _extract_target_and_args(arg_tokens, reply_message=reply_msg)
        if not tid:
            safe_send_message(
                chat_id,
                _format_user_not_found_msg(raw_c) + "\nФормат: <code>. выдать @user 5</code>",
                parse_mode="HTML",
            )
            return True
        amt, _ = _parse_scans_amount_from_tokens(rest)
        if not amt:
            safe_send_message(chat_id, "Формат: <code>. выдать @user 5</code>", parse_mode="HTML")
            return True
        if not is_adm and amt > 100:
            safe_send_message(chat_id, "⛔️ Модератор может выдать максимум 100 сканов за раз.")
            return True
        ensure_user(tid)
        with db_conn() as conn:
            conn.cursor().execute("UPDATE users SET free_limit = free_limit + ? WHERE user_id = ?", (amt, tid))
        safe_send_message(tid, f"⚡ На твой баланс начислено <b>+{amt} сканов</b>!", parse_mode="HTML")
        safe_send_message(chat_id, f"✅ Начислено <b>+{amt} сканов</b> пользователю <code>{tid}</code>.", parse_mode="HTML")
        return True

    if not is_adm:
        safe_send_message(chat_id, "⛔️ Эта команда доступна только владельцу бота.")
        return True

    if low in ("спонсоры", "оп", "sponsors"):
        t, kb = build_sponsors_admin_screen()
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if low in ("новая волна оп", "волна оп", "сброс бонуса оп"):
        new_cfg = bump_op_reward_wave()
        safe_send_message(
            chat_id,
            f"🔄 Открыта <b>волна бонусов №{new_cfg['wave']}</b>!\n"
            f"Текущая награда: <b>{html.escape(format_op_reward_label(new_cfg))}</b>.\n"
            "Теперь все пользователи смогут снова забрать награду после подписки на актуальные каналы.",
            parse_mode="HTML",
        )
        return True

    if low == "награда оп" or low.startswith("награда оп "):
        arg = body[10:].strip()
        if not arg:
            cfg = get_op_reward_config()
            safe_send_message(
                chat_id,
                f"🎁 Текущая награда за подписку на все каналы: <b>{html.escape(format_op_reward_label(cfg))}</b> (волна №{cfg['wave']}).\n\n"
                "Изменить:\n"
                "• <code>. награда оп 1</code> — +1 бесплатный рейт\n"
                "• <code>. награда оп 2</code> — +2 бесплатных рейта\n"
                "• <code>. награда оп 24ч</code> — PRO на 24 часа\n"
                "• <code>. награда оп выкл</code> — без награды\n"
                "• <code>. новая волна оп</code> — дать забрать награду заново",
                parse_mode="HTML",
            )
            return True
        toks = arg.split()
        rtype, rval = parse_op_reward_token(toks[0], allow_plain_int=True)
        if rtype is None:
            safe_send_message(
                chat_id,
                "⚠️ Неверный формат награды. Примеры: <code>1</code>, <code>2</code>, <code>+3</code>, <code>24ч</code>, <code>выкл</code>.",
                parse_mode="HTML",
            )
            return True
        bump_w = any(t.lower() in ("волна", "новая", "new", "wave") for t in toks[1:])
        new_cfg = set_op_reward_config(rtype, rval, bump_wave=bump_w)
        safe_send_message(
            chat_id,
            f"✅ Награда за подписку на все каналы обновлена: <b>{html.escape(format_op_reward_label(new_cfg))}</b> (волна №{new_cfg['wave']}).",
            parse_mode="HTML",
        )
        return True

    if low.startswith("добавить спонсора "):
        parts = body.split()
        if len(parts) < 3:
            safe_send_message(
                chat_id,
                "Формат (награду в конце можно дописать: <code>+1</code>, <code>+2</code>, <code>24ч</code>):\n"
                "• Канал + спецссылка: <code>. добавить спонсора @channel https://t.me/+ссылка Название +1</code>\n"
                "• Приватный + спецссылка: <code>. добавить спонсора -1001234567890 https://t.me/+ссылка Название +1</code>\n"
                "• Публичный канал: <code>. добавить спонсора @channel Название +1</code>\n"
                "• Просто ссылка: <code>. добавить спонсора https://t.me/+ссылка Название +1</code>",
                parse_mode="HTML",
            )
            return True

        raw_first = parts[2].strip()
        tail = parts[3:]
        url_arg = ""
        norm_cid = normalize_sponsor_chat_id(raw_first)
        raw_first_url = normalize_tg_url(raw_first)

        if norm_cid:
            if tail and is_valid_button_url(normalize_tg_url(tail[0])):
                url_arg = normalize_tg_url(tail[0])
                tail = tail[1:]
        elif is_valid_button_url(raw_first_url):
            url_arg = raw_first_url
        else:
            safe_send_message(
                chat_id,
                "⚠️ Укажи <code>@channel</code>, числовой ID (<code>-100...</code>) или ссылку <code>https://t.me/...</code>.",
                parse_mode="HTML",
            )
            return True

        inline_reward = None
        if tail:
            rt, rv = parse_op_reward_token(tail[-1], allow_plain_int=False)
            if rt is not None:
                inline_reward = (rt, rv)
                tail = tail[:-1]

        title_arg = " ".join(tail).strip()

        chat_ok = False
        if norm_cid:
            try:
                ch_info = bot.get_chat(parse_chat_id_for_api(norm_cid))
                chat_ok = True
                if not title_arg and getattr(ch_info, "title", ""):
                    title_arg = ch_info.title.strip()
            except Exception:
                chat_ok = False

        try:
            sid = add_sponsor_db(norm_cid, url_arg, title_arg)
        except Exception as err:
            safe_send_message(chat_id, f"⚠️ Ошибка: {html.escape(str(err))}")
            return True

        reward_note = ""
        if inline_reward is not None:
            rt, rv = inline_reward
            new_cfg = set_op_reward_config(rt, rv, bump_wave=(rt != "none"))
            reward_note = (
                f"\n🎁 Награда за ОП: <b>{html.escape(format_op_reward_label(new_cfg))}</b> "
                f"(волна <b>№{new_cfg['wave']}</b>)"
            )

        if norm_cid:
            shown_url = url_arg or f"https://t.me/{norm_cid.lstrip('@')}"
            warn = (
                ""
                if chat_ok
                else "\n\n⚠️ <i>Бот пока не видит этот канал — не забудь добавить бота администратором туда для проверки подписок!</i>"
            )
            mode_note = (
                "\n📊 <i>Кнопка ведёт по спецссылке (спонсор увидит приход), а бот проверяет реальную подписку.</i>"
                if url_arg
                else ""
            )
            safe_send_message(
                chat_id,
                f"✅ Спонсор <b>№{sid}</b> добавлен!\n"
                f"Канал: <b>{html.escape(title_arg or norm_cid)}</b> (<code>{html.escape(norm_cid)}</code>)\n"
                f"Ссылка: <code>{html.escape(shown_url)}</code>{reward_note}{mode_note}{warn}",
                parse_mode="HTML",
            )
        else:
            safe_send_message(
                chat_id,
                f"✅ Спонсор <b>№{sid}</b> добавлен (по спецссылке)!\n"
                f"Название: <b>{html.escape(title_arg or 'Канал спонсора')}</b>\n"
                f"Ссылка: <code>{html.escape(url_arg)}</code>{reward_note}\n\n"
                "ℹ️ <i>Без ID канала бот не сможет проверить подписку через API, но покажет кнопку всем юзерам до подтверждения.</i>",
                parse_mode="HTML",
            )
        return True

    if low.startswith("удалить спонсора "):
        arg = body[17:].strip().lstrip("№" + chr(35))
        ok = delete_sponsor_db(arg)
        safe_send_message(
            chat_id,
            f"🗑 Спонсор <code>{html.escape(arg)}</code> удалён." if ok else "❌ Спонсор не найден.",
            parse_mode="HTML",
        )
        return True

    if low.startswith("спонсор вкл ") or low.startswith("спонсор выкл "):
        parts = body.split()
        if len(parts) < 3:
            safe_send_message(chat_id, "Формат: <code>. спонсор вкл 1</code> / <code>. спонсор выкл 1</code>", parse_mode="HTML")
            return True
        enable = parts[1].lower() == "вкл"
        arg = parts[2].strip().lstrip("№" + chr(35))
        ok = toggle_sponsor_active_db(arg, enable)
        safe_send_message(
            chat_id,
            f"{'✅ Спонсор включён' if enable else '⛔️ Спонсор отключён'}: <code>{html.escape(arg)}</code>."
            if ok
            else "❌ Спонсор не найден.",
            parse_mode="HTML",
        )
        return True

    if low in ("очистить кэш", "сбросить кэш", "очистить кеш", "сбросить кеш", "clear cache"):
        cleared = cache_clear_all()
        safe_send_message(
            chat_id,
            f"🗑 Кэш фото очищен (удалено записей: <b>{cleared}</b>).",
            parse_mode="HTML",
        )
        return True

    if low in ("тарифы", "plans"):
        t, kb = build_plans_admin_screen()
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if low == "сбросить тарифы":
        reset_plans_to_default_db()
        safe_send_message(chat_id, "✅ Тарифы сброшены к стандартным настройкам.")
        return True

    if low.startswith("добавить тариф "):
        parts = body.split()
        if len(parts) < 7:
            safe_send_message(
                chat_id,
                "Формат:\n<code>. добавить тариф id значение зв руб Название [лимит/д]</code>\n"
                "Пример:\n<code>. добавить тариф pro14 14д 280 349 ⚡ PRO 14 дней 12/д</code>",
                parse_mode="HTML",
            )
            return True
        pid = parts[2].strip().lower()
        val_tok = parts[3].strip().lower()
        if not (parts[4].isdigit() and parts[5].isdigit()):
            safe_send_message(chat_id, "⚠️ Цены в звёздах и рублях должны быть целыми числами.")
            return True
        stars_p, rub_p = int(parts[4]), int(parts[5])
        tail = parts[6:]
        daily_lim = 0
        m_dl = re.fullmatch(r"(\d{1,3})/(?:д|дн|d)", tail[-1].lower())
        if m_dl and len(tail) >= 2:
            daily_lim = int(m_dl.group(1))
            tail = tail[:-1]
        title = " ".join(tail).strip()

        m_sc = re.fullmatch(r"(\d{1,4})(?:скан(?:а|ов)?|scans?|s)", val_tok)
        m_hr = re.fullmatch(r"(\d{1,4})(?:ч|час|часа|часов|h)", val_tok)
        m_dy = re.fullmatch(r"(\d{1,4})(?:д|дн|дня|дней|d)", val_tok)
        m_wk = re.fullmatch(r"(\d{1,3})(?:н|нед|w)", val_tok)
        m_mo = re.fullmatch(r"(\d{1,3})(?:мес|mo)", val_tok)

        if m_sc:
            ptype, amount = "pack", int(m_sc.group(1))
        elif val_tok in ("навсегда", "life", "pro_life", "∞"):
            ptype, amount = "pro_life", 0
        elif m_hr:
            ptype, amount = "pro_hours", int(m_hr.group(1))
        elif m_wk:
            ptype, amount = ("pro7" if int(m_wk.group(1)) == 1 else "pro30"), int(m_wk.group(1)) * 7
        elif m_mo:
            ptype, amount = "pro30", int(m_mo.group(1)) * 30
        elif m_dy:
            days = int(m_dy.group(1))
            ptype, amount = ("pro7" if days <= 7 else "pro30"), days
        else:
            safe_send_message(
                chat_id,
                "⚠️ Непонятное значение тарифа. Используй: <code>10сканов</code>, <code>24ч</code>, <code>14д</code>, <code>1мес</code> или <code>навсегда</code>.",
                parse_mode="HTML",
            )
            return True

        try:
            saved_id = upsert_plan_db(pid, title, stars_p, rub_p, ptype, amount=amount, daily_limit=daily_lim)
            safe_send_message(
                chat_id,
                f"✅ Тариф <code>{html.escape(saved_id)}</code> сохранён: <b>{html.escape(title)}</b> — <b>{stars_p}⭐ / {rub_p}₽</b>.",
                parse_mode="HTML",
            )
        except Exception as err:
            safe_send_message(chat_id, f"⚠️ Ошибка: {html.escape(str(err))}")
        return True

    if low.startswith("цена "):
        parts = body.split()
        if len(parts) < 4 or not (parts[2].isdigit() and parts[3].isdigit()):
            safe_send_message(chat_id, "Формат: <code>. цена pack5 75 89</code>", parse_mode="HTML")
            return True
        ok = update_plan_prices_db(parts[1], stars=int(parts[2]), rub=int(parts[3]))
        safe_send_message(
            chat_id,
            f"✅ Цена тарифа <code>{html.escape(parts[1])}</code> обновлена: <b>{parts[2]}⭐ / {parts[3]}₽</b>."
            if ok
            else "❌ Тариф с таким ID не найден.",
            parse_mode="HTML",
        )
        return True

    if low.startswith("тариф вкл ") or low.startswith("тариф выкл "):
        parts = body.split()
        if len(parts) < 3:
            safe_send_message(chat_id, "Формат: <code>. тариф вкл id</code> / <code>. тариф выкл id</code>", parse_mode="HTML")
            return True
        enable = parts[1].lower() == "вкл"
        ok = toggle_plan_active_db(parts[2], enable)
        safe_send_message(
            chat_id,
            f"{'✅ Тариф включён' if enable else '⛔️ Тариф скрыт'}: <code>{html.escape(parts[2])}</code>."
            if ok
            else "❌ Тариф не найден.",
            parse_mode="HTML",
        )
        return True

    if low.startswith("удалить тариф "):
        pid = body[14:].strip().lower()
        ok = delete_plan_db(pid)
        safe_send_message(
            chat_id,
            f"🗑 Тариф <code>{html.escape(pid)}</code> удалён." if ok else "❌ Тариф не найден.",
            parse_mode="HTML",
        )
        return True

    if low in ("модераторы", "моды", "mods"):
        t, kb = build_mods_admin_screen()
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if low.startswith("добавить модератора "):
        tid, _, raw_c = _extract_target_and_args(body.split()[2:], reply_message=reply_msg)
        if not tid:
            safe_send_message(chat_id, _format_user_not_found_msg(raw_c), parse_mode="HTML")
            return True
        if is_admin(tid):
            safe_send_message(chat_id, "ℹ️ Этот пользователь уже является владельцем.")
            return True
        add_moderator_db(tid, added_by=uid)
        safe_send_message(tid, "🛡 Тебе выданы права <b>Модератора</b>! Используй кнопку панели в /start или <code>. помощь</code>.", parse_mode="HTML")
        safe_send_message(chat_id, f"✅ Пользователь <code>{tid}</code> назначен модератором.", parse_mode="HTML")
        return True

    if low in ("промокоды", "промо", "promos"):
        t, kb = build_promos_admin_screen()
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
        return True

    if low.startswith("создать промокод "):
        parts = body.split()
        if len(parts) < 4:
            safe_send_message(
                chat_id,
                "Формат: <code>. создать промокод награда КОД [лимит] [срок]</code>\n"
                "Пример: <code>. создать промокод 12ч NIGHT12 100 3д</code>",
                parse_mode="HTML",
            )
            return True
        ptype, val, extra = parse_promo_reward_token(parts[2])
        if not ptype:
            safe_send_message(
                chat_id,
                "⚠️ Неверная награда. Допустимо: <code>20%</code>, <code>5сканов</code>, "
                "<code>30м</code>, <code>12ч</code>, <code>7д</code>, <code>1мес</code>, <code>навсегда</code>, <code>тариф:pro7</code>.",
                parse_mode="HTML",
            )
            return True
        code = parts[3].strip().upper()
        if not re.fullmatch(r"[A-Z0-9_\-]{2,24}", code):
            safe_send_message(chat_id, "⚠️ Код должен состоять из латиницы и цифр (2–24 символа).")
            return True

        max_uses, dur_sec = 0, 0
        for opt in parts[4:]:
            if opt.isdigit() and max_uses == 0:
                max_uses = int(opt)
            else:
                parsed_d = parse_promo_duration_token(opt)
                if parsed_d:
                    dur_sec = parsed_d

        exp_at = create_promocode_db(code, ptype, val, max_uses=max_uses, duration_sec=dur_sec, extra_data=extra)
        rew_str = format_promo_reward(ptype, val, extra)
        safe_send_message(
            chat_id,
            f"✅ Промокод <code>{html.escape(code)}</code> создан!\n"
            f"Награда: <b>{html.escape(rew_str)}</b>\n"
            f"Лимит: <b>{max_uses if max_uses > 0 else '∞'}</b> | Срок: <b>{format_time_left(exp_at)}</b>",
            parse_mode="HTML",
        )
        return True

    if low.startswith("удалить промокод "):
        code = body[17:].strip().upper()
        ok = deactivate_promocode_db(code)
        safe_send_message(
            chat_id,
            f"🗑 Промокод <code>{html.escape(code)}</code> отключён." if ok else "❌ Промокод не найден.",
            parse_mode="HTML",
        )
        return True

    if low == "модель" or low.startswith("модель "):
        arg = body[6:].strip()
        if arg:
            parsed = parse_models_input(arg)
            if not parsed:
                safe_send_message(chat_id, "⚠️ Некорректное имя модели.")
                return True
            saved = set_active_models(parsed)
            safe_send_message(chat_id, f"✅ Активные модели: <code>{html.escape(', '.join(saved))}</code>", parse_mode="HTML")
            return True
        set_awaiting_model(uid)
        kb = InlineKeyboardMarkup(row_width=1)
        for m in PRESET_MODELS:
            kb.add(InlineKeyboardButton(f"🤖 {m}", callback_data=f"model:set:{m}"))
        kb.add(InlineKeyboardButton("❌ Отмена", callback_data="staff:home"))
        safe_send_message(
            chat_id,
            f"🧠 Текущие модели: <code>{html.escape(', '.join(get_active_models()))}</code>\n\n"
            "Выбери пресет кнопкой или отправь имя модели текстом:",
            parse_mode="HTML",
            reply_markup=kb,
        )
        return True

    if low == "рассылка":
        clear_pending_modes(uid)
        with _broadcast_lock:
            _broadcast_state[uid] = {"step": "await_content"}
        kb = InlineKeyboardMarkup()
        kb.add(InlineKeyboardButton("❌ Отмена", callback_data="bcast:cancel"))
        safe_send_message(
            chat_id,
            "📢 <b>Режим рассылки</b>\nПришли сообщение (текст, фото или пост) для рассылки всем пользователям:",
            parse_mode="HTML",
            reply_markup=kb,
        )
        return True

    if low in ("бэкап", "backup"):
        send_db_backup_to_chat(chat_id)
        return True

    if low in ("восстановить", "restore"):
        clear_pending_modes(uid)
        set_awaiting_restore(uid)
        safe_send_message(
            chat_id,
            "📥 <b>Восстановление базы данных</b>\n"
            "Пришли файл резервной копии <code>.db</code> документом в течение 10 минут.",
            parse_mode="HTML",
        )
        return True

    return False


@bot.message_handler(commands=["start"])
def cmd_start(message):
    uid = message.from_user.id
    chat_id = message.chat.id
    clear_pending_modes(uid)

    referrer_id = None
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) == 2:
        arg = parts[1].strip()
        if arg.startswith("ref_") and arg[4:].isdigit():
            referrer_id = int(arg[4:])
        elif arg.startswith("buy_"):
            plan_id = arg[4:].strip().lower()
            register_user_if_new(message.from_user, referrer_id=None)
            if is_user_banned(uid):
                return
            if get_plan_any(plan_id):
                send_stars_invoice_for_plan(chat_id, uid, plan_id)
                return

    register_user_if_new(message.from_user, referrer_id=referrer_id)
    if is_user_banned(uid):
        safe_send_message(chat_id, "🚫 Доступ к боту ограничен.")
        return

    _, _, _, is_adult = get_user_access(uid)
    if not is_adult and not is_staff(uid):
        safe_send_message(
            chat_id,
            "<b>Добро пожаловать в ADONIS PSL!</b>\n\n"
            "Бот предназначен строго для пользователей <b>18+</b>.\n"
            "Подтверди свой возраст, чтобы открыть меню и приступить к анализу:",
            parse_mode="HTML",
            reply_markup=build_adult_confirm_kb(),
        )
        return

    send_main_menu(chat_id, uid)


@bot.message_handler(commands=["buy", "shop", "pro_buy"])
def cmd_buy(message):
    touch_user(message.from_user)
    uid = message.from_user.id
    if is_user_banned(uid):
        return
    clear_pending_modes(uid)
    t, kb = build_buy_screen(uid, tab="pro")
    safe_send_message(message.chat.id, t, parse_mode="HTML", reply_markup=kb)


@bot.message_handler(commands=["ref", "invite"])
def cmd_ref(message):
    touch_user(message.from_user)
    uid = message.from_user.id
    if is_user_banned(uid):
        return
    clear_pending_modes(uid)
    t, kb = build_ref_screen(uid)
    safe_send_message(message.chat.id, t, parse_mode="HTML", reply_markup=kb)


@bot.message_handler(commands=["me", "profile"])
def cmd_me(message):
    touch_user(message.from_user)
    uid = message.from_user.id
    if is_user_banned(uid):
        return
    clear_pending_modes(uid)
    t, kb = build_me_screen(uid)
    safe_send_message(message.chat.id, t, parse_mode="HTML", reply_markup=kb)


@bot.message_handler(commands=["scale"])
def cmd_scale(message):
    touch_user(message.from_user)
    uid = message.from_user.id
    if is_user_banned(uid):
        return
    t, kb = build_scale_screen(get_user_gender(uid))
    safe_send_message(message.chat.id, t, parse_mode="HTML", reply_markup=kb)


@bot.message_handler(commands=["promo"])
def cmd_promo(message):
    touch_user(message.from_user)
    uid = message.from_user.id
    if is_user_banned(uid):
        return
    parts = (message.text or "").split(maxsplit=1)
    if len(parts) == 2 and parts[1].strip():
        _, _, res_msg = activate_promocode_for_user(uid, parts[1].strip())
        safe_send_message(message.chat.id, res_msg, parse_mode="HTML", reply_markup=build_main_menu_kb(uid))
        return
    clear_pending_modes(uid)
    set_awaiting_promo(uid)
    kb = InlineKeyboardMarkup()
    kb.add(InlineKeyboardButton("❌ Отмена", callback_data="menu:home"))
    safe_send_message(
        message.chat.id,
        "🎁 <b>Активация промокода</b>\nОтправь промокод ответным сообщением:",
        parse_mode="HTML",
        reply_markup=kb,
    )


@bot.message_handler(commands=["battle"])
def cmd_battle(message):
    touch_user(message.from_user)
    uid = message.from_user.id
    if is_user_banned(uid):
        return
    clear_pending_modes(uid)
    g = get_user_gender(uid)
    set_awaiting_battle(uid, gender=g, msg1=None)
    t, kb = build_battle_prompt_screen(g, has_first=False)
    safe_send_message(message.chat.id, t, parse_mode="HTML", reply_markup=kb)


@bot.message_handler(commands=["admin", "panel", "stats", "pro", "plans", "mods", "sponsors", "promos", "backup", "restore"])
def cmd_staff_slash(message):
    touch_user(message.from_user)
    uid = message.from_user.id
    chat_id = message.chat.id
    if not is_staff(uid):
        return
    cmd = (message.text or "").split()[0].lstrip("/").split("@")[0].lower()
    if cmd in ("admin", "panel"):
        t, kb = build_staff_panel(uid)
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
    elif cmd == "stats":
        safe_send_message(chat_id, build_stats_text(), parse_mode="HTML")
    elif cmd == "pro":
        arg = (message.text or "").split(maxsplit=1)[1].strip() if " " in (message.text or "") else "all"
        t, kb = build_pro_list_screen(arg)
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
    elif cmd == "plans" and is_admin(uid):
        t, kb = build_plans_admin_screen()
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
    elif cmd == "mods" and is_admin(uid):
        t, kb = build_mods_admin_screen()
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
    elif cmd == "sponsors" and is_admin(uid):
        t, kb = build_sponsors_admin_screen()
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
    elif cmd == "promos" and is_admin(uid):
        t, kb = build_promos_admin_screen()
        safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
    elif cmd == "backup" and is_admin(uid):
        send_db_backup_to_chat(chat_id)
    elif cmd == "restore" and is_admin(uid):
        clear_pending_modes(uid)
        set_awaiting_restore(uid)
        safe_send_message(chat_id, "📥 Пришли файл <code>.db</code> документом для восстановления БД.", parse_mode="HTML")


@bot.pre_checkout_query_handler(func=lambda q: True)
def handle_pre_checkout(query):
    try:
        payload = query.invoice_payload or ""
        parts = payload.split(":")
        if len(parts) < 3 or parts[0] != "plan" or not get_plan_any(parts[1]):
            bot.answer_pre_checkout_query(query.id, ok=False, error_message="Тариф больше не доступен.")
            return
        bot.answer_pre_checkout_query(query.id, ok=True)
    except Exception as e:
        log_error(f"pre_checkout error: {e}")


@bot.message_handler(content_types=["successful_payment"])
def handle_successful_payment(message):
    sp = message.successful_payment
    uid = message.from_user.id
    chat_id = message.chat.id
    payload = sp.invoice_payload or ""
    parts = payload.split(":")
    if len(parts) < 3 or parts[0] != "plan":
        return

    plan_id = parts[1]
    promo_code = parts[3] if len(parts) >= 4 else ""
    charge_id = sp.telegram_payment_charge_id or f"xtr_{uid}_{int(time.time())}"
    if not record_stars_payment(charge_id, uid, plan_id, int(sp.total_amount)):
        return

    plan = get_plan_any(plan_id)
    if not plan:
        return
    apply_plan_to_user(uid, plan_id)
    if promo_code:
        consume_discount_promo(uid, promo_code)

    safe_send_message(
        chat_id,
        f"✅ <b>Оплата Stars прошла успешно!</b>\n\n"
        f"Активирован тариф: <b>{html.escape(plan['title'])}</b> ({sp.total_amount} ⭐).\n"
        "Можешь сразу отправлять фото на анализ!",
        parse_mode="HTML",
        reply_markup=build_main_menu_kb(uid),
    )
    for adm in ADMIN_IDS:
        safe_send_message(
            adm,
            f"⭐ <b>Оплата Stars</b>\nЮзер: <code>{uid}</code>\n"
            f"Тариф: <b>{html.escape(plan['title'])}</b> ({sp.total_amount} ⭐)",
            parse_mode="HTML",
        )


def _run_growth_plan_async(chat_id, user_id, photo_hash):
    try:
        cached = cache_get(photo_hash)
        if not cached:
            safe_send_message(chat_id, "⚠️ Отчёт устарел в кэше — сделай свежий скан.")
            return
        scores_t, full_t, _, _, existing_plan, _, _, _ = cached
        if existing_plan:
            for chunk in split_long_html(f"<b>📈 Персональный план роста (30 дней)</b>\n\n{html.escape(existing_plan)}"):
                safe_send_message(chat_id, chunk, parse_mode="HTML")
            return

        gender = "f" if is_female_hash(photo_hash) else "m"
        report_ctx = f"{scores_t}\n\n{full_t}"[:3800]
        prompt = get_growth_plan_prompt(gender).format(report_context=report_ctx)
        raw, err = call_gemini_text(prompt, temperature=0.35, max_tokens=2000)
        if err or not raw:
            safe_send_message(chat_id, "⚠️ Не удалось сгенерировать план роста. Попробуй через минуту.")
            return
        plan_clean = clean_ai_text(raw)
        cache_set_growth_plan(photo_hash, plan_clean)
        for chunk in split_long_html(f"<b>📈 Персональный план роста (30 дней)</b>\n\n{html.escape(plan_clean)}"):
            safe_send_message(chat_id, chunk, parse_mode="HTML")
    finally:
        with _growth_busy_lock:
            _growth_busy.discard((user_id, photo_hash))


def _run_share_card_async(chat_id, user_id, photo_hash):
    try:
        cached = cache_get(photo_hash)
        if not cached:
            safe_send_message(chat_id, "⚠️ Отчёт не найден в кэше — отправь фото ещё раз.")
            return
        scores_t, _, _, _, _, share_fid, metrics_j, src_fid = cached
        if share_fid:
            try:
                bot.send_photo(chat_id, share_fid, caption="📤 Карточка готова — можно отправить другу или в сторис!")
                return
            except Exception:
                pass

        if not src_fid:
            safe_send_message(chat_id, "⚠️ Исходное фото не сохранилось для этого отчёта — сделай новый скан.")
            return

        raw_bytes = download_telegram_image_bytes(src_fid)
        proc_bytes, _ = preprocess_image_bytes(raw_bytes)
        gender = "f" if is_female_hash(photo_hash) else "m"
        metrics = deserialize_metrics(metrics_j) or extract_metrics_fallback(scores_t, gender=gender)
        if not metrics:
            safe_send_message(chat_id, "⚠️ Не удалось собрать данные для карточки.")
            return

        geom = analyze_face_geometry(proc_bytes, gender=gender)
        share_bytes = render_share_card(
            proc_bytes,
            metrics,
            bot_username=get_bot_username(),
            geom=geom,
            get_font_fn=get_font,
            crop_portrait_fn=crop_portrait_with_mesh,
        )
        with io.BytesIO(share_bytes) as bio:
            bio.name = "adonis_share.jpg"
            sent = bot.send_photo(
                chat_id,
                bio,
                caption="📤 Карточка готова — можно отправить другу или в сторис!",
            )
        if sent and getattr(sent, "photo", None):
            cache_set_share_file_id(photo_hash, sent.photo[-1].file_id)
    except Exception as e:
        log_error(f"_run_share_card_async({user_id}): {e}")
        safe_send_message(chat_id, "⚠️ Не удалось сгенерировать карточку. Попробуй ещё раз.")
    finally:
        with _share_busy_lock:
            _share_busy.discard((user_id, photo_hash))


def _run_rerate_async(chat_id, user_id, photo_hash):
    status_msg = safe_send_message(chat_id, "🔄 <b>Переоцениваю фото без кэша...</b>", parse_mode="HTML")
    try:
        cached = cache_get(photo_hash)
        if not cached:
            if status_msg:
                safe_edit_text("⚠️ Запись не найдена в кэше — отправь фото заново.", chat_id, status_msg.message_id)
            return
        src_fid = cached[7]
        if not src_fid:
            if status_msg:
                safe_edit_text("⚠️ Для этой записи не сохранён file_id исходного фото — отправь его заново.", chat_id, status_msg.message_id)
            return

        raw_bytes = download_telegram_image_bytes(src_fid)
        proc_bytes, _ = preprocess_image_bytes(raw_bytes)
        gender = "f" if is_female_hash(photo_hash) else "m"
        prof_mode = is_profile_hash(photo_hash)

        if prof_mode:
            res = run_profile_analysis_core(proc_bytes, gender=gender, source_file_id=src_fid, bypass_cache=True)
            if not res["ok"]:
                if status_msg:
                    safe_edit_text(f"⚠️ {html.escape(res['error'])}", chat_id, status_msg.message_id, parse_mode="HTML")
                return
            score = res.get("final_score")
            cat = res.get("category") or ""
            g_badge = "👩 Женский" if gender == "f" else "👨 Мужской"
            caption = (
                f"<b>📐 Боковой профиль PRO • {g_badge}</b> <i>(переоценка без кэша)</i>\n"
                f"Итог профиля: <b>{float(score):.1f}/10 — {html.escape(cat)}</b>"
                if score is not None
                else "<b>📐 Боковой профиль PRO (переоценка)</b>"
            )
            kb = build_post_scan_kb(res["photo_hash"], is_profile=True, viewer_is_staff=True)
            with io.BytesIO(res["card_bytes"]) as bio:
                bio.name = "adonis_profile_rerate.jpg"
                sent = bot.send_photo(chat_id, bio, caption=caption, parse_mode="HTML", reply_markup=kb)
            if sent and getattr(sent, "photo", None):
                cache_set_card_file_id(res["photo_hash"], sent.photo[-1].file_id)
        else:
            res = run_front_analysis_core(proc_bytes, gender=gender, source_file_id=src_fid, bypass_cache=True)
            if not res["ok"]:
                if status_msg:
                    safe_edit_text(f"⚠️ {html.escape(res['error'])}", chat_id, status_msg.message_id, parse_mode="HTML")
                return
            caption = build_front_result_caption(gender, res.get("metrics") or {}, delta=None, is_rerate=True)
            kb = build_post_scan_kb(res["photo_hash"], is_profile=False, viewer_is_staff=True)
            with io.BytesIO(res["card_bytes"]) as bio:
                bio.name = "adonis_rerate.jpg"
                sent = bot.send_photo(chat_id, bio, caption=caption, parse_mode="HTML", reply_markup=kb)
            if sent and getattr(sent, "photo", None):
                cache_set_card_file_id(res["photo_hash"], sent.photo[-1].file_id)

        if status_msg:
            safe_delete_message(chat_id, status_msg.message_id)
    except Exception as e:
        log_error(f"_run_rerate_async({user_id}): {e}")
        if status_msg:
            safe_edit_text("⚠️ Ошибка переоценки фото.", chat_id, status_msg.message_id)
    finally:
        with _rerate_busy_lock:
            _rerate_busy.discard((user_id, photo_hash))


def _run_broadcast_async(admin_id, chat_id, from_chat_id, msg_id):
    with db_conn() as conn:
        user_ids = [r[0] for r in conn.cursor().execute("SELECT user_id FROM users WHERE COALESCE(is_banned, 0) = 0").fetchall()]
    ok_cnt, fail_cnt = 0, 0
    for target_uid in user_ids:
        try:
            bot.copy_message(target_uid, from_chat_id, msg_id)
            ok_cnt += 1
        except Exception:
            fail_cnt += 1
        time.sleep(0.05)
    safe_send_message(
        chat_id,
        f"📢 <b>Рассылка завершена!</b>\n✅ Доставлено: <b>{ok_cnt}</b>\n❌ Не доставлено: <b>{fail_cnt}</b>",
        parse_mode="HTML",
    )


@bot.callback_query_handler(func=lambda call: True)
def handle_callbacks(call):
    uid = call.from_user.id
    chat_id = call.message.chat.id
    src_msg = call.message
    data = call.data or ""
    touch_user(call.from_user)

    if is_user_banned(uid):
        safe_answer_cb(call.id, "Доступ ограничен.", show_alert=True)
        return

    if not check_rate_limit(uid, "cb", min_interval=0.45, max_per_min=35):
        safe_answer_cb(call.id, "Слишком быстро, подожди секунду.")
        return

    if data == "adult:confirm":
        set_user_adult(uid)
        safe_answer_cb(call.id, "Возраст подтверждён!")
        send_main_menu(chat_id, uid, source_message=src_msg)
        return

    if data == "op:check":
        _, api_missing, unverified_missing, unverified_all_ids = check_user_required_subscriptions(
            uid, bypass_staff=False
        )
        if api_missing:
            shown_missing = api_missing + unverified_missing
            m_str = ", ".join(ch["title"] for ch in api_missing)[:130]
            safe_answer_cb(
                call.id,
                f"Подпишись на: {m_str} и нажми «Проверить» ещё раз!",
                show_alert=True,
            )
            t, kb = build_op_gate_screen(shown_missing, user_id=uid)
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if unverified_all_ids:
            add_user_op_confirmed_ids(uid, unverified_all_ids)

        bonus_note = ""
        if is_op_reward_available_for_user(uid):
            ok_rew, rew_desc = claim_op_reward(uid)
            if ok_rew:
                bonus_note = f"\n🎁 Начислена награда за подписку: <b>{html.escape(rew_desc)}</b>!"

        safe_answer_cb(call.id, "Подписка подтверждена!", show_alert=True)
        send_or_edit_screen(
            chat_id,
            "✅ <b>Подписка подтверждена!</b>\n"
            f"Доступ к оценке открыт — можешь сразу отправить фото анфас или выбрать режим в меню.{bonus_note}",
            reply_markup=build_main_menu_kb(uid),
            source_message=src_msg,
        )
        return

    if data == "menu:home":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        send_main_menu(chat_id, uid, source_message=src_msg)
        return

    if data == "menu:front":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        g = get_user_gender(uid)
        t, kb = build_front_prompt_screen(g)
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data == "menu:profile_scan" or data.startswith("prof_card:"):
        clear_pending_modes(uid)
        _, pro_tier, _, _ = get_user_access(uid)
        if pro_tier <= 0 and not is_staff(uid):
            safe_answer_cb(call.id, "Анализ бокового профиля доступен только с подпиской PRO!", show_alert=True)
            t, kb = build_buy_screen(uid, tab="pro")
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return
        if data.startswith("prof_card:"):
            ph = data.split(":", 1)[1]
            if is_valid_photo_hash(ph):
                g = "f" if is_female_hash(ph) else "m"
                set_user_gender(uid, g)
            else:
                g = get_user_gender(uid)
        else:
            g = get_user_gender(uid)
        safe_answer_cb(call.id)
        set_awaiting_profile(uid, gender=g)
        t, kb = build_profile_prompt_screen(g)
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data == "menu:battle":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        g = get_user_gender(uid)
        set_awaiting_battle(uid, gender=g, msg1=None)
        t, kb = build_battle_prompt_screen(g, has_first=False)
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data.startswith("toggle_g:"):
        mode = data.split(":", 1)[1]
        cur_g = get_user_gender(uid)
        new_g = "f" if cur_g == "m" else "m"
        set_user_gender(uid, new_g)
        g_lbl = "👩 Женская" if new_g == "f" else "👨 Мужская"
        safe_answer_cb(call.id, f"Шкала: {g_lbl}")
        if mode == "front":
            clear_pending_modes(uid)
            t, kb = build_front_prompt_screen(new_g)
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        elif mode == "profile":
            _, pro_tier, _, _ = get_user_access(uid)
            if pro_tier <= 0 and not is_staff(uid):
                t, kb = build_buy_screen(uid, tab="pro")
                send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
                return
            set_awaiting_profile(uid, gender=new_g)
            t, kb = build_profile_prompt_screen(new_g)
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        elif mode == "battle":
            b_item, _ = get_awaiting_battle(uid)
            msg1 = b_item.get("msg1") if b_item else None
            set_awaiting_battle(uid, gender=new_g, msg1=msg1)
            t, kb = build_battle_prompt_screen(new_g, has_first=bool(msg1))
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        else:
            send_main_menu(chat_id, uid, source_message=src_msg)
        return

    if data.startswith("pickg:"):
        parts = data.split(":")
        if len(parts) == 3:
            mode, g = parts[1], normalize_gender(parts[2])
            set_user_gender(uid, g)
            g_lbl = "👩 Женская" if g == "f" else "👨 Мужская"
            safe_answer_cb(call.id, f"Выбрана {g_lbl} шкала")
            if mode == "front":
                clear_pending_modes(uid)
                t, kb = build_front_prompt_screen(g)
                send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            elif mode == "profile":
                _, pro_tier, _, _ = get_user_access(uid)
                if pro_tier <= 0 and not is_staff(uid):
                    t, kb = build_buy_screen(uid, tab="pro")
                    send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
                    return
                set_awaiting_profile(uid, gender=g)
                t, kb = build_profile_prompt_screen(g)
                send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            elif mode == "battle":
                set_awaiting_battle(uid, gender=g, msg1=None)
                t, kb = build_battle_prompt_screen(g, has_first=False)
                send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data.startswith("setg:"):
        g = normalize_gender(data.split(":", 1)[1])
        set_user_gender(uid, g)
        safe_answer_cb(call.id, "Шкала переключена!")
        t, kb = build_me_screen(uid)
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data == "menu:buy":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        t, kb = build_buy_screen(uid, tab="pro")
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data.startswith("buy:tab:"):
        tab = data.split(":", 2)[2]
        safe_answer_cb(call.id)
        t, kb = build_buy_screen(uid, tab=tab)
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data == "menu:ref":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        t, kb = build_ref_screen(uid)
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data == "menu:me":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        t, kb = build_me_screen(uid)
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data == "menu:scale":
        safe_answer_cb(call.id)
        t, kb = build_scale_screen(get_user_gender(uid))
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data.startswith("scale:"):
        g = normalize_gender(data.split(":", 1)[1])
        safe_answer_cb(call.id)
        t, kb = build_scale_screen(g)
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data == "menu:promo":
        clear_pending_modes(uid)
        set_awaiting_promo(uid)
        safe_answer_cb(call.id)
        kb = InlineKeyboardMarkup()
        kb.add(InlineKeyboardButton("❌ Отмена", callback_data="menu:home"))
        send_or_edit_screen(
            chat_id,
            "<b>🎁 Ввод промокода</b>\n\nОтправь свой промокод текстовым сообщением:",
            reply_markup=kb,
            source_message=src_msg,
        )
        return

    if data == "menu:channel_bonus":
        safe_answer_cb(call.id)
        if not is_op_reward_available_for_user(uid):
            safe_send_message(chat_id, "✅ Награда за текущую волну уже получена или отключена.")
            return
        t, kb = build_channel_bonus_screen()
        send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
        return

    if data == "channel:check":
        channels = get_required_bonus_channels()
        if not channels:
            safe_answer_cb(call.id)
            return
        if not is_op_reward_available_for_user(uid):
            safe_answer_cb(call.id, "Награда уже получена!", show_alert=True)
            return

        _, api_missing, _, unverified_all_ids = check_user_required_subscriptions(
            uid, bypass_staff=False
        )
        if api_missing:
            m_str = ", ".join(ch["title"] for ch in api_missing)[:130]
            safe_answer_cb(
                call.id,
                f"Подпишись на: {m_str} и нажми ещё раз!",
                show_alert=True,
            )
            return

        if unverified_all_ids:
            add_user_op_confirmed_ids(uid, unverified_all_ids)

        ok_rew, rew_desc = claim_op_reward(uid)
        if ok_rew:
            safe_answer_cb(call.id, f"Награда начислена: {rew_desc}!"[:190], show_alert=True)
            send_main_menu(chat_id, uid, source_message=src_msg)
        else:
            safe_answer_cb(call.id, "Награда уже была получена.", show_alert=True)
        return

    if data.startswith("buy:plan:"):
        pid = data.split(":", 2)[2]
        plan = get_plan_any(pid)
        if not plan:
            safe_answer_cb(call.id, "Тариф больше не доступен.", show_alert=True)
            return
        pr = get_plan_pricing(pid, user_id=uid)
        safe_answer_cb(call.id)
        back_tab = "packs" if plan["type"] == "pack" else "pro"
        kb = InlineKeyboardMarkup(row_width=1)
        kb.add(
            InlineKeyboardButton(
                f"⭐ Оплатить Stars ({pr['stars']} ⭐)",
                callback_data=f"pay:stars:{pid}",
            )
        )
        if crypto_client.is_enabled():
            kb.add(
                InlineKeyboardButton(
                    f"🤖 Оплатить @CryptoBot ({pr['rub']} ₽)",
                    callback_data=f"pay:crypto:{pid}",
                )
            )
        sup_url = get_support_url()
        if sup_url and is_valid_button_url(sup_url):
            kb.add(InlineKeyboardButton("💬 Оплата картой / Поддержка", url=sup_url))
        kb.add(InlineKeyboardButton("⬅️ К тарифам", callback_data=f"buy:tab:{back_tab}"))

        promo_note = (
            f"\n🎁 Скидка <b>-{pr['discount_pct']}%</b> (<code>{html.escape(pr['promo_code'])}</code>)"
            if pr["promo_code"]
            else ""
        )
        hit_note = " 🔥 ХИТ" if pid in HIT_PLAN_IDS else ""
        send_or_edit_screen(
            chat_id,
            f"<b>{html.escape(plan['title'])}{hit_note}</b>\n\n"
            f"{html.escape(plan.get('desc') or '')}{promo_note}\n\n"
            f"Цена: <b>{pr['stars']} ⭐</b> или <b>{pr['rub']} ₽</b>\n"
            "Выбери удобный способ оплаты:",
            reply_markup=kb,
            source_message=src_msg,
        )
        return

    if data.startswith("pay:stars:"):
        pid = data.split(":", 2)[2]
        safe_answer_cb(call.id)
        send_stars_invoice_for_plan(chat_id, uid, pid)
        return

    if data.startswith("pay:crypto:"):
        pid = data.split(":", 2)[2]
        safe_answer_cb(call.id, "Создаю счёт...")
        send_crypto_invoice_for_plan(chat_id, uid, pid)
        return

    if data == "buy:my_invoices":
        safe_answer_cb(call.id)
        invs = get_active_crypto_invoices_for_user(uid)
        if not invs:
            safe_send_message(chat_id, "Нет активных неоплаченных счетов.")
            return
        kb = InlineKeyboardMarkup(row_width=1)
        lines = ["<b>🧾 Твои активные счета CryptoBot:</b>\n"]
        for inv_id, pid, _, rub_amt, pay_url, exp_at in invs[:5]:
            p = get_plan_any(pid)
            t_name = p["title"] if p else pid
            lines.append(f"• №{inv_id} — <b>{html.escape(t_name)}</b> ({rub_amt} ₽, осталось {format_time_left(exp_at)})")
            kb.add(InlineKeyboardButton(f"🔄 Проверить №{inv_id}", callback_data=f"crypto:check:{inv_id}"))
        kb.add(InlineKeyboardButton("⬅️ К тарифам", callback_data="buy:tab:pro"))
        send_or_edit_screen(chat_id, "\n".join(lines), reply_markup=kb, source_message=src_msg)
        return

    if data.startswith("crypto:check:"):
        inv_id_s = data.split(":", 2)[2]
        if not inv_id_s.isdigit():
            safe_answer_cb(call.id)
            return
        inv_id = int(inv_id_s)
        row = get_crypto_invoice_by_id(inv_id)
        if not row or row[1] != uid:
            safe_answer_cb(call.id, "Счёт не найден.", show_alert=True)
            return
        if row[5] == "paid":
            safe_answer_cb(call.id, "Счёт уже оплачен и зачислен!", show_alert=True)
            return
        items, err = crypto_client.get_invoices([inv_id])
        if err or not items:
            safe_answer_cb(call.id, "Не удалось проверить статус. Попробуй через пару секунд.", show_alert=True)
            return
        st = (items[0].get("status") or "").lower()
        if st == "paid":
            safe_answer_cb(call.id, "Оплата подтверждена!", show_alert=True)
            on_crypto_invoice_paid(inv_id, items[0])
        elif st == "expired":
            mark_crypto_invoice_status(inv_id, "expired")
            safe_answer_cb(call.id, "Срок действия счёта истёк.", show_alert=True)
        else:
            safe_answer_cb(call.id, "Оплата ещё не поступила. Заверши перевод в @CryptoBot.", show_alert=True)
        return

    if data.startswith("crypto:cancel:"):
        inv_id_s = data.split(":", 2)[2]
        if inv_id_s.isdigit():
            inv_id = int(inv_id_s)
            row = get_crypto_invoice_by_id(inv_id)
            if row and row[1] == uid and row[5] == "active":
                mark_crypto_invoice_status(inv_id, "cancelled")
                crypto_client.delete_invoice(inv_id)
                safe_answer_cb(call.id, "Счёт отменён.")
                send_or_edit_screen(chat_id, "❌ Счёт отменён.", source_message=src_msg)
                return
        safe_answer_cb(call.id)
        return

    if data.startswith("detail:"):
        ph = data.split(":", 1)[1]
        if not is_valid_photo_hash(ph):
            safe_answer_cb(call.id, "Отчёт устарел — сделай свежий скан.", show_alert=True)
            return
        cached = cache_get(ph)
        if not cached:
            safe_answer_cb(call.id, "Отчёт устарел в кэше — отправь фото заново.", show_alert=True)
            return
        safe_answer_cb(call.id)
        scores_t, full_t = cached[0], cached[1]
        txt = f"<b>📋 Подробный анатомический разбор</b>\n\n{html.escape(scores_t)}"
        if full_t:
            txt += f"\n\n{html.escape(full_t)}"
        for chunk in split_long_html(txt):
            safe_send_message(chat_id, chunk, parse_mode="HTML")
        return

    if data.startswith("growth:"):
        ph = data.split(":", 1)[1]
        if not is_valid_photo_hash(ph):
            safe_answer_cb(call.id, "Отчёт устарел — сделай свежий скан.", show_alert=True)
            return
        _, pro_tier, _, _ = get_user_access(uid)
        if pro_tier <= 0 and not is_staff(uid):
            safe_answer_cb(call.id, "Персональный план роста доступен только в PRO!", show_alert=True)
            t, kb = build_buy_screen(uid, tab="pro")
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return
        if not cache_get(ph):
            safe_answer_cb(call.id, "Отчёт устарел в кэше — сделай свежий скан.", show_alert=True)
            return
        with _growth_busy_lock:
            if (uid, ph) in _growth_busy:
                safe_answer_cb(call.id, "План уже готовится...")
                return
            _growth_busy.add((uid, ph))
        safe_answer_cb(call.id, "Готовлю план роста...")
        threading.Thread(target=_run_growth_plan_async, args=(chat_id, uid, ph), daemon=True).start()
        return

    if data.startswith("share:"):
        ph = data.split(":", 1)[1]
        if not is_valid_photo_hash(ph):
            safe_answer_cb(call.id, "Отчёт устарел — отправь фото заново.", show_alert=True)
            return
        if not cache_get(ph):
            safe_answer_cb(call.id, "Отчёт устарел в кэше — сделай свежий скан.", show_alert=True)
            return
        with _share_busy_lock:
            if (uid, ph) in _share_busy:
                safe_answer_cb(call.id, "Карточка уже создаётся...")
                return
            _share_busy.add((uid, ph))
        safe_answer_cb(call.id, "Рисую карточку для сторис...")
        threading.Thread(target=_run_share_card_async, args=(chat_id, uid, ph), daemon=True).start()
        return

    if data.startswith("rerate:"):
        if not is_staff(uid):
            safe_answer_cb(call.id, "Доступно только персоналу.", show_alert=True)
            return
        ph = data.split(":", 1)[1]
        if not is_valid_photo_hash(ph):
            safe_answer_cb(call.id, "Некорректный хэш отчёта.", show_alert=True)
            return
        cached = cache_get(ph)
        if not cached or not cached[7]:
            safe_answer_cb(call.id, "Запись устарела в кэше — отправь фото заново.", show_alert=True)
            return
        with _rerate_busy_lock:
            if (uid, ph) in _rerate_busy:
                safe_answer_cb(call.id, "Уже переоценивается...")
                return
            _rerate_busy.add((uid, ph))
        safe_answer_cb(call.id, "Переоцениваю без кэша...")
        threading.Thread(target=_run_rerate_async, args=(chat_id, uid, ph), daemon=True).start()
        return

    if data.startswith("staff:") or data.startswith("model:") or data.startswith("bcast:"):
        if not is_staff(uid):
            safe_answer_cb(call.id, "Нет прав.", show_alert=True)
            return

        if data == "staff:home":
            clear_pending_modes(uid)
            safe_answer_cb(call.id)
            t, kb = build_staff_panel(uid)
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data == "staff:stats":
            safe_answer_cb(call.id)
            kb = InlineKeyboardMarkup()
            kb.add(InlineKeyboardButton("🔄 Обновить", callback_data="staff:stats"))
            kb.add(InlineKeyboardButton("⬅️ В панель", callback_data="staff:home"))
            send_or_edit_screen(chat_id, build_stats_text(), reply_markup=kb, source_message=src_msg)
            return

        if data == "staff:help":
            safe_answer_cb(call.id)
            kb = InlineKeyboardMarkup()
            kb.add(InlineKeyboardButton("⬅️ В панель", callback_data="staff:home"))
            send_or_edit_screen(chat_id, build_staff_help_text(uid), reply_markup=kb, source_message=src_msg)
            return

        if data.startswith("staff:pro:"):
            flt = data.split(":", 2)[2]
            safe_answer_cb(call.id)
            t, kb = build_pro_list_screen(flt)
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data.startswith("staff:users:"):
            pg_s = data.split(":", 2)[2]
            pg = int(pg_s) if pg_s.isdigit() else 1
            safe_answer_cb(call.id)
            t, kb = build_users_page_screen(pg)
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if not is_admin(uid):
            safe_answer_cb(call.id, "Доступно только владельцу.", show_alert=True)
            return

        if data == "staff:plans":
            safe_answer_cb(call.id)
            t, kb = build_plans_admin_screen()
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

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
                "Отправь ссылку на канал, <code>@username</code> или ID (можно сразу со спецссылкой через пробел):\n"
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
            safe_answer_cb(call.id)
            t, kb = build_mods_admin_screen()
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data == "staff:models":
            safe_answer_cb(call.id)
            set_awaiting_model(uid)
            kb = InlineKeyboardMarkup(row_width=1)
            for m in PRESET_MODELS:
                kb.add(InlineKeyboardButton(f"🤖 {m}", callback_data=f"model:set:{m}"))
            kb.add(InlineKeyboardButton("⬅️ В панель", callback_data="staff:home"))
            send_or_edit_screen(
                chat_id,
                f"<b>🤖 Модели ИИ</b>\nАктивные: <code>{html.escape(', '.join(get_active_models()))}</code>\n\n"
                "Нажми на пресет или отправь список моделей текстом:",
                reply_markup=kb,
                source_message=src_msg,
            )
            return

        if data.startswith("model:set:"):
            m_name = data.split(":", 2)[2]
            saved = set_active_models([m_name])
            clear_awaiting_model(uid)
            safe_answer_cb(call.id, f"Выбрана модель {m_name}")
            t, kb = build_staff_panel(uid)
            send_or_edit_screen(
                chat_id,
                f"✅ Активная модель: <code>{html.escape(', '.join(saved))}</code>\n\n{t}",
                reply_markup=kb,
                source_message=src_msg,
            )
            return

        if data == "staff:clearcache":
            cleared = cache_clear_all()
            safe_answer_cb(call.id, f"Очищено записей: {cleared}", show_alert=True)
            t, kb = build_staff_panel(uid)
            send_or_edit_screen(
                chat_id,
                f"🗑 Кэш фото очищен (удалено: <b>{cleared}</b>).\n\n{t}",
                reply_markup=kb,
                source_message=src_msg,
            )
            return

        if data == "staff:backup":
            safe_answer_cb(call.id, "Создаю бэкап...")
            send_db_backup_to_chat(chat_id)
            return

        if data == "staff:restore":
            clear_pending_modes(uid)
            set_awaiting_restore(uid)
            safe_answer_cb(call.id)
            kb = InlineKeyboardMarkup()
            kb.add(InlineKeyboardButton("❌ Отмена", callback_data="staff:home"))
            send_or_edit_screen(
                chat_id,
                "📥 <b>Восстановление базы данных</b>\n\n"
                "Отправь файл резервной копии <code>.db</code> документом в течение 10 минут.",
                reply_markup=kb,
                source_message=src_msg,
            )
            return

        if data == "staff:broadcast":
            clear_pending_modes(uid)
            with _broadcast_lock:
                _broadcast_state[uid] = {"step": "await_content"}
            safe_answer_cb(call.id)
            kb = InlineKeyboardMarkup()
            kb.add(InlineKeyboardButton("❌ Отмена", callback_data="bcast:cancel"))
            send_or_edit_screen(
                chat_id,
                "📢 <b>Режим рассылки</b>\nПришли сообщение (текст, фото или пост) — я покажу предпросмотр перед отправкой.",
                reply_markup=kb,
                source_message=src_msg,
            )
            return

        if data == "bcast:cancel":
            clear_broadcast_state(uid)
            safe_answer_cb(call.id, "Рассылка отменена.")
            t, kb = build_staff_panel(uid)
            send_or_edit_screen(chat_id, t, reply_markup=kb, source_message=src_msg)
            return

        if data == "bcast:confirm":
            with _broadcast_lock:
                st = _broadcast_state.pop(uid, None)
            if not st or st.get("step") != "confirm":
                safe_answer_cb(call.id, "Сессия рассылки истекла.")
                return
            safe_answer_cb(call.id, "Рассылка запущена!")
            send_or_edit_screen(
                chat_id,
                "🚀 Рассылка запущена в фоне. По завершении придёт отчёт.",
                source_message=src_msg,
            )
            threading.Thread(
                target=_run_broadcast_async,
                args=(uid, chat_id, st["from_chat_id"], st["message_id"]),
                daemon=True,
            ).start()
            return


@bot.message_handler(content_types=["photo", "document"])
def handle_media_messages(message):
    uid = message.from_user.id
    chat_id = message.chat.id
    touch_user(message.from_user)

    if is_user_banned(uid):
        return

    if is_admin(uid) and is_awaiting_broadcast(uid):
        with _broadcast_lock:
            _broadcast_state[uid] = {
                "step": "confirm",
                "from_chat_id": chat_id,
                "message_id": message.message_id,
            }
        kb = InlineKeyboardMarkup(row_width=2)
        kb.row(
            InlineKeyboardButton("✅ Разослать всем", callback_data="bcast:confirm"),
            InlineKeyboardButton("❌ Отмена", callback_data="bcast:cancel"),
        )
        safe_send_message(chat_id, "Подтвердить рассылку этого сообщения всем пользователям?", reply_markup=kb)
        return

    if is_admin(uid) and is_awaiting_restore(uid) and getattr(message, "document", None):
        doc = message.document
        fname = (getattr(doc, "file_name", "") or "").lower()
        if fname.endswith(".db") or fname.endswith(".sqlite") or fname.endswith(".sqlite3"):
            clear_awaiting_restore(uid)
            if getattr(doc, "file_size", 0) and doc.file_size > MAX_DB_RESTORE_SIZE:
                safe_send_message(chat_id, "⚠️ Файл БД слишком большой (макс. 50 МБ).")
                return
            tmp_path = os.path.join(tempfile.gettempdir(), f"restore_{uid}_{int(time.time())}.db")
            try:
                finfo = bot.get_file(doc.file_id)
                data = bot.download_file(finfo.file_path)
                with open(tmp_path, "wb") as f:
                    f.write(data)
                ok, u_cnt, s_cnt, err = restore_db_from_file(tmp_path)
                if ok:
                    safe_send_message(
                        chat_id,
                        f"✅ <b>База данных восстановлена!</b>\n👥 Юзеров: <b>{u_cnt}</b> | 📸 Сканов: <b>{s_cnt}</b>",
                        parse_mode="HTML",
                    )
                else:
                    safe_send_message(chat_id, f"❌ Ошибка восстановления: {html.escape(err)}")
            except Exception as e:
                safe_send_message(chat_id, f"❌ Ошибка загрузки БД: {html.escape(str(e))}")
            finally:
                if os.path.isfile(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
            return

    if not check_rate_limit(uid, "media", min_interval=1.0, max_per_min=15):
        return

    _, _, _, is_adult = get_user_access(uid)
    if not is_adult and not is_staff(uid):
        safe_send_message(
            chat_id,
            "⚠️ Сначала подтверди, что тебе есть 18 лет:",
            reply_markup=build_adult_confirm_kb(),
        )
        return

    file_id, file_err = _extract_image_file_id(message)
    if file_err or not file_id:
        safe_send_message(chat_id, f"⚠️ {file_err or 'Пришли фото изображением.'}")
        return

    if not ensure_op_subscribed(chat_id, uid):
        return

    battle_item, battle_exp = get_awaiting_battle(uid)
    if battle_exp:
        safe_send_message(chat_id, "⏳ Время ожидания баттла истекло — запускаю обычный анализ анфас.")
    elif battle_item is not None:
        mg_id = getattr(message, "media_group_id", None)
        if mg_id and battle_item.get("msg1") is None:
            with _battle_album_lock:
                if mg_id not in _battle_album_buf:
                    _battle_album_buf[mg_id] = {
                        "user_id": uid,
                        "chat_id": chat_id,
                        "gender": battle_item["gender"],
                        "files": [file_id],
                    }
                    threading.Thread(target=_flush_battle_album, args=(mg_id,), daemon=True).start()
                else:
                    _battle_album_buf[mg_id]["files"].append(file_id)
            return

        if battle_item.get("msg1") is None:
            set_awaiting_battle(uid, gender=battle_item["gender"], msg1=file_id)
            t, kb = build_battle_prompt_screen(battle_item["gender"], has_first=True)
            safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
            return
        else:
            pop_awaiting_battle(uid)
            start_battle_job(chat_id, uid, battle_item["msg1"], file_id, battle_item["gender"])
            return

    is_prof, prof_exp, prof_gender = pop_awaiting_profile(uid)
    if prof_exp:
        safe_send_message(chat_id, "⏳ Время ожидания профиля истекло — анализирую как обычный анфас.")
        is_prof = False

    if not acquire_user(uid):
        safe_send_message(chat_id, "⏳ Твоё прошлое фото ещё анализируется. Дождись результата!")
        return

    ok_consume, pro_tier, used_pro, used_extra, is_staff_free = _consume_single_scan_or_reject(chat_id, uid)
    if not ok_consume:
        release_user(uid)
        return

    priority = get_user_priority(uid, pro_tier)
    q_len = _scan_queue.qsize()
    prio_tag = "⚡ PRO-приоритет" if priority <= 2 else (f"позиция в очереди: {q_len + 1}" if q_len > 0 else "обработка")
    gender = prof_gender if is_prof else get_user_gender(uid)
    mode_lbl = "📐 Анализирую боковой профиль PRO..." if is_prof else "🧬 Сканирую 500 точек..."
    status_msg = safe_send_message(chat_id, f"<b>{mode_lbl}</b> ({prio_tag})", parse_mode="HTML")

    task = {
        "kind": "profile" if is_prof else "front",
        "chat_id": chat_id,
        "user_id": uid,
        "file_id": file_id,
        "gender": gender,
        "status_msg_id": status_msg.message_id if status_msg else None,
        "used_pro": used_pro,
        "used_extra": used_extra,
        "is_staff_free": is_staff_free,
    }
    if not enqueue_scan_task(task, priority):
        _refund_task(task)
        release_user(uid)
        if status_msg:
            safe_edit_text("⚠️ Очередь временно переполнена. Скан возвращён на баланс.", chat_id, status_msg.message_id)


@bot.message_handler(content_types=["text"])
def handle_text_messages(message):
    uid = message.from_user.id
    chat_id = message.chat.id
    touch_user(message.from_user)

    if is_user_banned(uid):
        return

    text = sanitize_command_text(message.text or "")
    if not text:
        return

    if is_admin(uid) and is_awaiting_broadcast(uid):
        with _broadcast_lock:
            _broadcast_state[uid] = {
                "step": "confirm",
                "from_chat_id": chat_id,
                "message_id": message.message_id,
            }
        kb = InlineKeyboardMarkup(row_width=2)
        kb.row(
            InlineKeyboardButton("✅ Разослать всем", callback_data="bcast:confirm"),
            InlineKeyboardButton("❌ Отмена", callback_data="bcast:cancel"),
        )
        safe_send_message(chat_id, "Подтвердить рассылку этого сообщения всем пользователям?", reply_markup=kb)
        return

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

    if is_awaiting_promo(uid):
        clear_awaiting_promo(uid)
        _, _, res_msg = activate_promocode_for_user(uid, text)
        safe_send_message(chat_id, res_msg, parse_mode="HTML", reply_markup=build_main_menu_kb(uid))
        return

    safe_send_message(
        chat_id,
        "📸 Отправь <b>фото лица анфас</b> для анализа или выбери нужный раздел в меню:",
        parse_mode="HTML",
        reply_markup=build_main_menu_kb(uid),
    )


def setup_bot_commands():
    try:
        bot.set_my_commands(
            [
                BotCommand("start", "Главное меню"),
                BotCommand("buy", "Тарифы и PRO"),
                BotCommand("battle", "Баттл 1 на 1"),
                BotCommand("me", "Мой профиль и баланс"),
                BotCommand("ref", "Бесплатный PRO за друзей"),
                BotCommand("promo", "Ввести промокод"),
                BotCommand("scale", "Шкала PSL (1.0–10.0)"),
            ],
            scope=BotCommandScopeDefault(),
        )
        for adm in ADMIN_IDS:
            try:
                bot.set_my_commands(
                    [
                        BotCommand("start", "Главное меню"),
                        BotCommand("admin", "Админ-панель"),
                        BotCommand("stats", "Статистика"),
                        BotCommand("pro", "Список PRO"),
                        BotCommand("plans", "Тарифы"),
                        BotCommand("sponsors", "Спонсоры (ОП)"),
                        BotCommand("mods", "Модераторы"),
                        BotCommand("promos", "Промокоды"),
                        BotCommand("backup", "Бэкап БД"),
                    ],
                    scope=BotCommandScopeChat(adm),
                )
            except Exception:
                pass
    except Exception as e:
        log_error(f"setup_bot_commands: {e}")


def _auto_backup_loop():
    while True:
        time.sleep(AUTO_BACKUP_INTERVAL)
        if ADMIN_IDS:
            send_db_backup_to_chat(ADMIN_IDS[0], caption_prefix="🕒 Ежедневный автобэкап БД")


def _pro_reminder_loop():
    time.sleep(60)
    while True:
        try:
            expiring = fetch_expiring_pro_users(PRO_REMINDER_WINDOW)
            for uid, pro_tier, pro_until in expiring:
                mark_pro_reminded(uid, pro_until)
                left_s = format_time_left(pro_until)
                kb = InlineKeyboardMarkup(row_width=1)
                kb.add(InlineKeyboardButton("👑 Продлить PRO", callback_data="buy:tab:pro"))
                safe_send_message(
                    uid,
                    "⏳ <b>Напоминание о подписке PRO</b>\n\n"
                    f"Твоя PRO-подписка истекает через <b>{left_s}</b> (до {format_datetime_from_ts(pro_until)}).\n"
                    "Продли доступ заранее, чтобы сохранить дневные лимиты, анализ профиля, план роста и приоритет в очереди 👇",
                    parse_mode="HTML",
                    reply_markup=kb,
                )
                time.sleep(0.08)
        except Exception as e:
            log_error(f"_pro_reminder_loop: {e}")
        time.sleep(PRO_REMINDER_INTERVAL)


def main():
    print(f"[BOOT] DB_PATH = {DB_PATH}")
    init_db()
    ensure_user_columns()
    load_active_models_from_db()
    load_plans_from_db()
    load_moderators_from_db()
    load_sponsors_from_db()
    load_op_reward_from_db()
    is_mediapipe_available()

    try:
        with db_conn() as conn:
            c = conn.cursor()
            c.execute("SELECT value FROM bot_settings WHERE key = 'prices_v2_migrated'")
            if not c.fetchone():
                c.execute("UPDATE plans SET stars = 50, rub = 100 WHERE plan_id = 'pack5'")
                c.execute("UPDATE plans SET stars = 100, rub = 200 WHERE plan_id = 'pack15'")
                c.execute("UPDATE plans SET stars = 170, rub = 300 WHERE plan_id = 'pro7'")
                c.execute("INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('prices_v2_migrated', '1')")
        load_plans_from_db()
    except Exception as e:
        log_error(f"prices_v2_migrated: {e}")

    try:
        with db_conn() as conn:
            c = conn.cursor()
            c.execute("SELECT value FROM bot_settings WHERE key = 'prices_v3_migrated'")
            if not c.fetchone():
                v3_updates = [
                    ("pack3", 45, 59, None),
                    ("pack5", 75, 89, None),
                    ("pack15", 160, 199, None),
                    ("pack30", 280, 349, None),
                    ("pro24h", 80, 99, None),
                    ("pro7", 195, 249, None),
                    ("pro14", 280, 349, 0),
                    ("pro30", 390, 490, None),
                    ("pro180", 790, 990, None),
                    ("pro_life", 1990, 2490, None),
                ]
                for pid, st_val, rub_val, act_val in v3_updates:
                    if act_val is None:
                        c.execute(
                            "UPDATE plans SET stars = ?, rub = ? WHERE plan_id = ?",
                            (st_val, rub_val, pid),
                        )
                    else:
                        c.execute(
                            "UPDATE plans SET stars = ?, rub = ?, is_active = ? WHERE plan_id = ?",
                            (st_val, rub_val, act_val, pid),
                        )
                    if c.rowcount == 0 and pid in DEFAULT_PLANS:
                        p = DEFAULT_PLANS[pid]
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
                                st_val,
                                rub_val,
                                p["type"],
                                int(p["amount"]),
                                int(p.get("daily_limit", 0)),
                                int(p.get("sort_order", 100)),
                                int(p.get("is_active", 1)) if act_val is None else act_val,
                            ),
                        )
                c.execute("INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('prices_v3_migrated', '1')")
                print("[Plans] Цены тарифов обновлены по миграции prices_v3_migrated.")
        load_plans_from_db()
    except Exception as e:
        log_error(f"prices_v3_migrated: {e}")

    try:
        with db_conn() as conn:
            c = conn.cursor()
            c.execute("SELECT value FROM bot_settings WHERE key = 'scale10_scores_reset_v1'")
            if not c.fetchone():
                c.execute("UPDATE users SET best_score = 0.0, last_score = 0.0, prev_score = 0.0")
                c.execute("INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('scale10_scores_reset_v1', '1')")
                print("[DB] Старые рекорды /8 сброшены для перехода на шкалу 1.0–10.0.")
    except Exception as e:
        log_error(f"scale10_scores_reset_v1: {e}")

    get_font(16, bold=False)
    get_font(16, bold=True)
    try:
        with db_conn() as conn:
            c = conn.cursor()
            c.execute("SELECT value FROM bot_settings WHERE key = 'cyrillic_font_fix_v1'")
            if not c.fetchone():
                c.execute("UPDATE photo_cache SET card_file_id = '', card_image = NULL, share_file_id = ''")
                c.execute("INSERT OR REPLACE INTO bot_settings (key, value) VALUES ('cyrillic_font_fix_v1', '1')")
                print("[Fonts] Кэш старых карточек очищен для перерисовки с кириллицей.")
    except Exception as e:
        log_error(f"cyrillic_font_fix_v1: {e}")

    setup_bot_commands()

    for idx in range(SCAN_WORKERS):
        threading.Thread(
            target=_scan_worker_loop,
            args=(idx + 1,),
            name=f"scan-worker-{idx + 1}",
            daemon=True,
        ).start()

    if crypto_client.is_enabled():
        poller = CryptoInvoicePoller(
            client=crypto_client,
            fetch_active_fn=fetch_active_crypto_invoices_for_poller,
            on_paid_fn=on_crypto_invoice_paid,
            on_expired_fn=on_crypto_invoice_expired,
            interval=25,
            log_fn=log_error,
        )
        poller.start()
        print("[CryptoBot] Автопроверка счетов запущена.")

    threading.Thread(target=_pro_reminder_loop, name="pro-reminder", daemon=True).start()

    if ADMIN_IDS:
        threading.Thread(target=_auto_backup_loop, name="auto-backup", daemon=True).start()

    uname = get_bot_username()
    print(f"[BOOT] Adonis PSL Bot (@{uname}) успешно запущен! Тарифов: {len(PLANS)}, воркеров: {SCAN_WORKERS}.")

    while True:
        try:
            bot.infinity_polling(timeout=45, long_polling_timeout=30, skip_pending=True)
        except Exception as exc:
            log_error(f"Polling exception: {exc}")
            time.sleep(5)


if __name__ == "__main__":
    main()