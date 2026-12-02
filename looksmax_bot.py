import base64
import gc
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
                if not line or line.startswith("#") or "=" not in line:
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

if _RAW_CHANNEL_ID.startswith(("https://t.me/", "http://t.me/", "t.me/")):
    _ch_slug = _RAW_CHANNEL_ID.split("t.me/", 1)[1].strip("/").split("?", 1)[0]
    if _ch_slug.startswith("+") or _ch_slug.startswith("joinchat"):
        print(
            "[ENV] ВНИМАНИЕ: в CHANNEL_ID указана invite-ссылка. "
            "Для приватного канала укажи числовой ID (-100...) в CHANNEL_ID, а ссылку — в CHANNEL_URL."
        )
        if not CHANNEL_URL:
            CHANNEL_URL = _RAW_CHANNEL_ID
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
AUTO_BACKUP_INTERVAL = 86400
BATTLE_SCAN_COST = 2

REF_MILESTONES = [
    (5, 1),
    (15, 7),
    (35, 30),
]

DEFAULT_PLANS = {
    "pack5": {
        "title": "⚡ 5 сканов",
        "desc": "Пакет из 5 сканов внешности (не сгорают)",
        "stars": 50,
        "rub": 100,
        "type": "pack",
        "amount": 5,
        "daily_limit": 0,
        "sort_order": 10,
        "is_active": 1,
    },
    "pack15": {
        "title": "🔥 15 сканов",
        "desc": "Выгодный пакет из 15 сканов внешности (не сгорают)",
        "stars": 100,
        "rub": 200,
        "type": "pack",
        "amount": 15,
        "daily_limit": 0,
        "sort_order": 20,
        "is_active": 1,
    },
    "pro7": {
        "title": "✨ PRO на неделю",
        "desc": f"До {PRO7_DAILY_LIMIT} сканов/день, анализ профиля, план роста и повышенный приоритет на {PRO7_DAYS} дней",
        "stars": 170,
        "rub": 300,
        "type": "pro7",
        "amount": PRO7_DAYS,
        "daily_limit": PRO7_DAILY_LIMIT,
        "sort_order": 30,
        "is_active": 1,
    },
    "pro30": {
        "title": f"👑 PRO на {PRO30_DAYS} дней",
        "desc": f"До {PRO30_DAILY_LIMIT} сканов/день, анализ профиля, план роста и приоритет на {PRO30_DAYS} дней",
        "stars": 300,
        "rub": 500,
        "type": "pro30",
        "amount": PRO30_DAYS,
        "daily_limit": PRO30_DAILY_LIMIT,
        "sort_order": 40,
        "is_active": 1,
    },
    "pro180": {
        "title": "🌟 PRO на 6 месяцев",
        "desc": f"До {PRO30_DAILY_LIMIT} сканов/день, анализ профиля, план роста и приоритет на {PRO180_DAYS} дней",
        "stars": 500,
        "rub": 1000,
        "type": "pro30",
        "amount": PRO180_DAYS,
        "daily_limit": PRO30_DAILY_LIMIT,
        "sort_order": 50,
        "is_active": 1,
    },
    "pro_life": {
        "title": "💎 PRO Навсегда",
        "desc": f"До {PRO_LIFE_DAILY_LIMIT} сканов/день, анализ профиля, топ-приоритет и все будущие функции",
        "stars": 1500,
        "rub": 2000,
        "type": "pro_life",
        "amount": 0,
        "daily_limit": PRO_LIFE_DAILY_LIMIT,
        "sort_order": 60,
        "is_active": 1,
    },
}

_plans_lock = threading.Lock()
PLANS = {k: dict(v) for k, v in DEFAULT_PLANS.items()}
_mods_lock = threading.Lock()
_moderators = set()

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
_db_maintenance_lock = threading.Lock()
_growth_busy = set()
_growth_busy_lock = threading.Lock()
_share_busy = set()
_share_busy_lock = threading.Lock()
_rate_lock = threading.Lock()
_rate_buckets = {}
_rate_last_prune = 0.0

_scan_queue = queue.PriorityQueue()
_scan_seq = itertools.count()


def get_today_str():
    return time.strftime("%Y-%m-%d")


def format_date_from_ts(ts):
    return time.strftime("%d.%m.%Y", time.localtime(ts))


def format_datetime_from_ts(ts):
    return time.strftime("%d.%m.%Y %H:%M", time.localtime(ts))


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


def is_channel_bonus_enabled():
    if not CHANNEL_ID:
        return False
    valid_id = (
        CHANNEL_ID.startswith("@")
        or (CHANNEL_ID.startswith("-") and CHANNEL_ID[1:].isdigit())
        or CHANNEL_ID.isdigit()
    )
    return bool(valid_id and (CHANNEL_URL or CHANNEL_ID.startswith("@")))


def get_channel_chat_id():
    if CHANNEL_ID.startswith("-") and CHANNEL_ID[1:].isdigit():
        return int(CHANNEL_ID)
    if CHANNEL_ID.isdigit():
        return int(CHANNEL_ID)
    return CHANNEL_ID


def get_channel_url():
    if CHANNEL_URL:
        return CHANNEL_URL
    if CHANNEL_ID.startswith("@"):
        return f"https://t.me/{CHANNEL_ID.lstrip('@')}"
    return ""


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
        if contact.startswith(("http://", "https://", "tg://")):
            return contact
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


def clear_pending_modes(user_id):
    clear_awaiting_profile(user_id)
    clear_awaiting_battle(user_id)
    clear_broadcast_state(user_id)
    clear_awaiting_model(user_id)
    clear_awaiting_promo(user_id)
    clear_awaiting_restore(user_id)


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
            CREATE TABLE IF NOT EXISTS daily_stats (
                day TEXT PRIMARY KEY,
                scans INTEGER DEFAULT 0
            )
            """
        )


def create_db_backup_file():
    stamp = time.strftime("%Y%m%d_%H%M%S")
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


def reset_model_cooldowns():
    with _key_lock:
        _model_blocked_until.clear()
        _pair_blocked_until.clear()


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
    if pid in PLANS:
        return PLANS[pid]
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
            (pid, title.strip()[:64], desc.strip()[:240], stars, rub, plan_type, amount, daily_limit, int(sort_order), int(is_active)),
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


def ensure_user_columns():
    with db_conn() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(users)")
        existing = {row[1] for row in cursor.fetchall()}
        adding_ref_credited = "ref_credited" not in existing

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
            ("scans_count", "INTEGER DEFAULT 0"),
            ("best_score", "REAL DEFAULT 0.0"),
            ("last_score", "REAL DEFAULT 0.0"),
            ("prev_score", "REAL DEFAULT 0.0"),
            ("active_promo", "TEXT DEFAULT ''"),
            ("ref_milestone_claimed", "INTEGER DEFAULT 0"),
            ("channel_bonus_claimed", "INTEGER DEFAULT 0"),
            ("gender", "TEXT DEFAULT 'm'"),
        ]
        for col, col_def in migrations:
            if col not in existing:
                cursor.execute(f"ALTER TABLE users ADD COLUMN {col} {col_def}")

        # Старые рефералы (до перехода на зачёт после 1-го скана) уже были засчитаны на /start
        if adding_ref_credited:
            cursor.execute(
                "UPDATE users SET ref_credited = 1 WHERE referred_by IS NOT NULL"
            )

        cursor.execute(
            """
            UPDATE users
            SET pro_tier = 2, pro_until = 0
            WHERE is_premium = 1 AND COALESCE(pro_tier, 0) = 0
            """
        )

        # Автозаполнение источника PRO для уже существующих подписчиков (из платежей, рефералок и промо)
        cursor.execute(
            """
            UPDATE users
            SET pro_source = (
                SELECT plan_id FROM stars_payments
                WHERE stars_payments.user_id = users.user_id
                  AND plan_id IN ('pro7', 'pro30', 'pro180', 'pro_life')
                ORDER BY created_at DESC LIMIT 1
            )
            WHERE COALESCE(pro_tier, 0) > 0 AND COALESCE(pro_source, '') = ''
              AND EXISTS (
                  SELECT 1 FROM stars_payments
                  WHERE stars_payments.user_id = users.user_id
                    AND plan_id IN ('pro7', 'pro30', 'pro180', 'pro_life')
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
                  AND plan_id IN ('pro7', 'pro30', 'pro180', 'pro_life')
                ORDER BY paid_at DESC LIMIT 1
            )
            WHERE COALESCE(pro_tier, 0) > 0 AND COALESCE(pro_source, '') = ''
              AND EXISTS (
                  SELECT 1 FROM crypto_payments
                  WHERE crypto_payments.user_id = users.user_id
                    AND status = 'paid'
                    AND plan_id IN ('pro7', 'pro30', 'pro180', 'pro_life')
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
                  AND plan_id IN ('pro7', 'pro30', 'pro180', 'pro_life')
                ORDER BY id DESC LIMIT 1
            )
            WHERE COALESCE(pro_tier, 0) > 0 AND COALESCE(pro_source, '') = ''
              AND EXISTS (
                  SELECT 1 FROM payment_requests
                  WHERE payment_requests.user_id = users.user_id
                    AND status = 'approved'
                    AND plan_id IN ('pro7', 'pro30', 'pro180', 'pro_life')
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
                  WHERE pu.user_id = users.user_id AND pc.promo_type = 'pro_days'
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


PRO_SOURCE_LABELS = {
    "pro7": "💳 куплен (неделя)",
    "pro30": "💳 куплен (месяц)",
    "pro180": "💳 куплен (6 мес.)",
    "pro_life": "💎 куплен (навсегда)",
    "ref": "🤝 за друзей",
    "promo": "🎁 по промокоду",
    "admin": "👑 выдан админом",
}


def format_pro_source(source, pro_tier=0):
    key = (source or "").strip().lower()
    if key in PRO_SOURCE_LABELS:
        return PRO_SOURCE_LABELS[key]
    if key:
        plan = get_plan_any(key)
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
    """Регистрирует нового пользователя и привязывает referred_by.
    Зачёт реферала и выдача наград происходят в credit_referral_on_first_scan() после первого скана."""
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
    """Засчитывает реферала пригласившему после первого выполненного скана друга."""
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

        had_active_paid = (
            cur_tier in (1, 3)
            and cur_until > now
            and cur_source in ("pro7", "pro30", "pro180")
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
                        "UPDATE users SET is_premium = 1, pro_tier = 1, pro_until = ?, pro_source = ? WHERE user_id = ?",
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
                "UPDATE users SET is_premium = 0, pro_tier = 0, pro_until = 0, pro_source = '', pro_daily_limit = 0 WHERE user_id = ?",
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
def grant_pro_seconds_to_user(user_id, duration_sec, source="admin", tier=1, daily_limit=0):
    """Выдаёт или продлевает срочный PRO на точное количество секунд."""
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

        # Не понижаем дневной лимит, если уже активен более высокий PRO
        eff_cur_dl = cur_dl if cur_dl > 0 else get_pro_daily_limit_for_tier(cur_tier)
        eff_new_dl = dl if dl > 0 else get_pro_daily_limit_for_tier(tier)
        if is_active_timed and eff_cur_dl > eff_new_dl:
            final_tier = cur_tier
            final_dl = cur_dl
        else:
            final_tier = tier
            final_dl = dl

        paid_sources = {"pro7", "pro30", "pro180"} | set(PLANS.keys())
        keep_paid = is_active_timed and cur_source in paid_sources and source in ("ref", "promo", "admin")
        final_source = cur_source if keep_paid else source

        c.execute(
            """
            UPDATE users
            SET is_premium = 1, pro_tier = ?, pro_until = ?, pro_source = ?, pro_daily_limit = ?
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
                    pro_source = ?, pro_daily_limit = ?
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
):
    stored_blob = None if card_file_id else card_image
    with db_conn() as conn:
        cursor = conn.cursor()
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
    """Парсит награду промокода. Возвращает (promo_type, value, extra_data):
    - 15% -> ('discount', 15, '')
    - 5сканов / 5s -> ('scans', 5, '')
    - навсегда / pro_life -> ('pro_life', 0, '')
    - тариф:pro7 / plan:pro180 -> ('plan', 0, 'pro7')
    - 3pro / pro30м / прем2ч / pro7д / 12ч / 3д / 1нед / 2мес -> ('pro_sec', seconds, '')
    """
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
                "UPDATE users SET is_premium = 1, pro_tier = 2, pro_until = 0, pro_source = 'promo', pro_daily_limit = 0 WHERE user_id = ?",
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
            dur_sec = int(val) if ptype == "pro_sec" else int(val) * 86400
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
    with db_conn() as conn:
        c = conn.cursor()
        c.execute("SELECT COALESCE(channel_bonus_claimed, 0) FROM users WHERE user_id = ?", (user_id,))
        row = c.fetchone()
        return bool(row and row[0])


def claim_channel_bonus(user_id):
    ensure_user(user_id)
    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            UPDATE users
            SET channel_bonus_claimed = 1,
                free_limit = free_limit + ?
            WHERE user_id = ? AND COALESCE(channel_bonus_claimed, 0) = 0
            """,
            (CHANNEL_SUB_BONUS, user_id),
        )
        return c.rowcount > 0


_mp_lock = threading.Lock()
_mp_mode = None
_mp_detector = None


def _init_mediapipe():
    global _mp_mode, _mp_detector
    if _mp_mode is not None:
        return _mp_mode != "unavailable"

    if mp is None or np is None:
        _mp_mode = "unavailable"
        log_error("MediaPipe или NumPy не установлены (режим визуальной оценки).")
        return False

    try:
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            _mp_detector = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.45,
            )
            _mp_mode = "solutions"
            print("[MediaPipe] Активен режим FaceMesh (500 3D-точек с полным охватом лица).")
            return True
    except Exception as e:
        log_error(f"MediaPipe FaceMesh не запустился, пробую Tasks API: {e}")

    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        if not os.path.exists(FACE_LANDMARKER_MODEL_PATH):
            print("[MediaPipe] Скачиваю модель face_landmarker.task...")
            resp = requests.get(FACE_LANDMARKER_MODEL_URL, timeout=30)
            resp.raise_for_status()
            with open(FACE_LANDMARKER_MODEL_PATH, "wb") as f:
                f.write(resp.content)

        base_options = mp_python.BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL_PATH)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            output_facial_transformation_matrixes=True,
        )
        _mp_detector = mp_vision.FaceLandmarker.create_from_options(options)
        _mp_mode = "tasks"
        print("[MediaPipe] Активен режим FaceLandmarker Tasks API (500 точек + 3D-матрица).")
        return True
    except Exception as e:
        _mp_mode = "unavailable"
        log_error(f"MediaPipe Tasks API недоступен: {e}")
        return False


def is_mediapipe_available():
    with _mp_lock:
        return _init_mediapipe()


def _detect_face_landmarks(img_rgb_np):
    with _mp_lock:
        if not _init_mediapipe():
            return None, None
        try:
            if _mp_mode == "solutions":
                res = _mp_detector.process(img_rgb_np)
                if not res.multi_face_landmarks:
                    return None, None
                lms_3d = [(lm.x, lm.y, lm.z) for lm in res.multi_face_landmarks[0].landmark]
                return lms_3d, None

            if _mp_mode == "tasks":
                mp_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(img_rgb_np),
                )
                res = _mp_detector.detect(mp_img)
                if not res.face_landmarks:
                    return None, None
                lms_3d = [(lm.x, lm.y, lm.z) for lm in res.face_landmarks[0]]
                t_mat = None
                if getattr(res, "facial_transformation_matrixes", None):
                    t_mat = np.array(res.facial_transformation_matrixes[0], dtype=np.float64)
                return lms_3d, t_mat
        except Exception as e:
            log_error(f"Ошибка MediaPipe: {e}")
            return None, None
    return None, None


def _expand_landmarks_to_500(lms_3d):
    """Достраивает базовые 478 точек MediaPipe (включая радужки) до полных 500 точек лица:
    верхний контур лба до линии роста волос (11), срединная дуга лба (7), скуло-челюстные опорные точки (4)."""
    pts = list(lms_3d)
    if len(pts) < 468:
        return pts

    if len(pts) < 478:
        def _mid(i1, i2):
            return (
                (pts[i1][0] + pts[i2][0]) * 0.5,
                (pts[i1][1] + pts[i2][1]) * 0.5,
                (pts[i1][2] + pts[i2][2]) * 0.5,
            )

        rc = _mid(33, 133)
        lc = _mid(362, 263)
        re_ring = [rc, _mid(159, 33), _mid(159, 133), _mid(145, 133), _mid(145, 33)]
        le_ring = [lc, _mid(386, 362), _mid(386, 263), _mid(374, 263), _mid(374, 362)]
        pts = pts[:468] + re_ring + le_ring
    else:
        pts = pts[:478]

    p10 = pts[10]
    p152 = pts[152]
    up_x = p10[0] - p152[0]
    up_y = p10[1] - p152[1]
    up_z = p10[2] - p152[2]

    def _clamp_pt(x, y, z):
        return (max(0.004, min(0.996, x)), max(0.004, min(0.996, y)), z)

    hairline_bases = [21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251]
    for i, base_idx in enumerate(hairline_bases):
        t = (i - 5) / 5.0
        arch = math.cos(t * math.pi * 0.5)
        lift = 0.065 + 0.095 * arch
        inward = 0.055 * (1.0 - arch)
        bx, by, bz = pts[base_idx]
        nx = bx + up_x * lift + (p10[0] - bx) * inward
        ny = by + up_y * lift
        nz = bz + up_z * lift + 0.015 * (1.0 - arch)
        pts.append(_clamp_pt(nx, ny, nz))

    mid_forehead_bases = [54, 103, 67, 10, 297, 332, 284]
    for i, base_idx in enumerate(mid_forehead_bases):
        t = (i - 3) / 3.0
        arch = math.cos(t * math.pi * 0.5)
        lift = 0.035 + 0.048 * arch
        bx, by, bz = pts[base_idx]
        nx = bx + up_x * lift + (p10[0] - bx) * 0.025 * (1.0 - arch)
        ny = by + up_y * lift
        nz = bz + up_z * lift
        pts.append(_clamp_pt(nx, ny, nz))

    def _blend3(i1, i2, i3, w1, w2, w3):
        return _clamp_pt(
            pts[i1][0] * w1 + pts[i2][0] * w2 + pts[i3][0] * w3,
            pts[i1][1] * w1 + pts[i2][1] * w2 + pts[i3][1] * w3,
            pts[i1][2] * w1 + pts[i2][2] * w2 + pts[i3][2] * w3,
        )

    pts.append(_blend3(234, 172, 61, 0.34, 0.36, 0.30))
    pts.append(_blend3(454, 397, 291, 0.34, 0.36, 0.30))
    pts.append(_blend3(132, 172, 136, 0.25, 0.50, 0.25))
    pts.append(_blend3(361, 397, 365, 0.25, 0.50, 0.25))

    return pts


def _classify_face_shape(w_forehead, w_cheek, w_jaw, h_face):
    if w_cheek <= 1:
        return "Овальное"
    ratio_hw = h_face / w_cheek
    jaw_to_cheek = w_jaw / w_cheek
    forehead_to_cheek = w_forehead / w_cheek

    if ratio_hw >= 1.52:
        return "Прямоугольное" if jaw_to_cheek >= 0.78 else "Вытянутое"
    if ratio_hw <= 1.24:
        return "Квадратное" if jaw_to_cheek >= 0.80 else "Круглое"
    if forehead_to_cheek > jaw_to_cheek + 0.11 and jaw_to_cheek < 0.74:
        return "Сердцевидное"
    if jaw_to_cheek < 0.74 and forehead_to_cheek < 0.86:
        return "Ромбовидное"
    if jaw_to_cheek >= 0.82 and forehead_to_cheek >= 0.84:
        return "Квадратное" if ratio_hw < 1.38 else "Прямоугольное"
    return "Овальное"


def _align_landmarks_3d(lms_3d, w, h, transform_matrix=None):
    pts3 = np.array([(x * w, y * h, z * w) for (x, y, z) in lms_3d], dtype=np.float64)

    if len(pts3) >= 478:
        re3, le3 = pts3[468], pts3[473]
    else:
        re3 = (pts3[33] + pts3[133]) * 0.5
        le3 = (pts3[362] + pts3[263]) * 0.5

    origin = (re3 + le3) * 0.5

    vx_lm = (
        (pts3[454] - pts3[234]) * 0.45
        + (pts3[263] - pts3[33]) * 0.35
        + (pts3[362] - pts3[133]) * 0.20
    )
    nx_lm = float(np.linalg.norm(vx_lm))
    if nx_lm < 1e-6:
        return None
    ex_lm = vx_lm / nx_lm

    vy_lm_raw = ((pts3[152] + pts3[17]) * 0.5) - ((pts3[10] + pts3[9]) * 0.5)
    vy_lm = vy_lm_raw - np.dot(vy_lm_raw, ex_lm) * ex_lm
    ny_lm = float(np.linalg.norm(vy_lm))
    if ny_lm < 1e-6:
        return None
    ey_lm = vy_lm / ny_lm

    ex, ey = ex_lm, ey_lm
    if transform_matrix is not None:
        try:
            mat = np.asarray(transform_matrix, dtype=np.float64)
            if mat.shape == (4, 4):
                u, _, vt = np.linalg.svd(mat[:3, :3])
                rot_m = u @ vt
                if np.linalg.det(rot_m) < 0:
                    u[:, -1] *= -1.0
                    rot_m = u @ vt
                ex_mat = np.array([rot_m[0, 0], -rot_m[1, 0], -rot_m[2, 0]], dtype=np.float64)
                ey_mat = np.array([-rot_m[0, 1], rot_m[1, 1], rot_m[2, 1]], dtype=np.float64)
                ex_mat /= max(1e-9, float(np.linalg.norm(ex_mat)))
                ey_mat = ey_mat - np.dot(ey_mat, ex_mat) * ex_mat
                ey_mat /= max(1e-9, float(np.linalg.norm(ey_mat)))
                if np.dot(ex_mat, ex_lm) > 0.65 and np.dot(ey_mat, ey_lm) > 0.65:
                    ex, ey = ex_mat, ey_mat
        except Exception as e:
            log_error(f"3D matrix alignment fallback: {e}")

    yaw_deg = math.degrees(math.atan2(-ex[2], max(1e-6, ex[0])))
    pitch_deg = math.degrees(math.atan2(-ey[2], max(1e-6, ey[1])))
    roll_deg = math.degrees(math.atan2(ex[1], max(1e-6, ex[0])))

    rel = pts3 - origin
    x_proj = rel @ ex
    y_proj = rel @ ey

    re_rel = re3 - origin
    le_rel = le3 - origin
    re_2d = (float(np.dot(re_rel, ex)), float(np.dot(re_rel, ey)))
    le_2d = (float(np.dot(le_rel, ex)), float(np.dot(le_rel, ey)))

    res_roll = math.atan2(le_2d[1] - re_2d[1], le_2d[0] - re_2d[0])
    cos_r, sin_r = math.cos(-res_roll), math.sin(-res_roll)

    x_final = x_proj * cos_r - y_proj * sin_r
    y_final = x_proj * sin_r + y_proj * cos_r
    rpts = list(zip(x_final.tolist(), y_final.tolist()))

    re_c = (re_2d[0] * cos_r - re_2d[1] * sin_r, re_2d[0] * sin_r + re_2d[1] * cos_r)
    le_c = (le_2d[0] * cos_r - le_2d[1] * sin_r, le_2d[0] * sin_r + le_2d[1] * cos_r)

    pose = {
        "yaw": round(yaw_deg, 1),
        "pitch": round(pitch_deg, 1),
        "roll": round(roll_deg, 1),
    }
    return rpts, re_c, le_c, pose


def _box_blur_2d(arr, k=5):
    """Быстрое O(N) сглаживание 2D-массива через интегральное изображение (без OpenCV)."""
    r = k // 2
    if r <= 0 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return arr.copy()
    p = np.pad(arr.astype(np.float64), ((r, r), (r, r)), mode="edge")
    cs = np.zeros((p.shape[0] + 1, p.shape[1] + 1), dtype=np.float64)
    cs[1:, 1:] = np.cumsum(np.cumsum(p, axis=0), axis=1)
    hh, ww = arr.shape
    out = (
        cs[k : k + hh, k : k + ww]
        - cs[0:hh, k : k + ww]
        - cs[k : k + hh, 0:ww]
        + cs[0:hh, 0:ww]
    ) / float(k * k)
    return out.astype(np.float32)


def _extract_poly_roi(img_np, lms_px, indices):
    h, w = img_np.shape[:2]
    pts = [(lms_px[i][0], lms_px[i][1]) for i in indices if i < len(lms_px)]
    if len(pts) < 3:
        return None, None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(w, int(math.ceil(max(xs))) + 1)
    y1 = min(h, int(math.ceil(max(ys))) + 1)
    if (x1 - x0) < 8 or (y1 - y0) < 6:
        return None, None
    patch = img_np[y0:y1, x0:x1].astype(np.float32)
    local_pts = [(px - x0, py - y0) for px, py in pts]
    mask_img = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(mask_img).polygon(local_pts, fill=255)
    mask = np.array(mask_img) > 0
    if int(mask.sum()) < 24:
        return None, None
    return patch, mask


def _filter_skin_mask(patch, base_mask):
    """Отсекает блики, глубокую тень и волосы (чёлку), оставляя чистую кожу."""
    r = patch[:, :, 0]
    g = patch[:, :, 1]
    b = patch[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin_m = base_mask & (y >= 32.0) & (y <= 244.0) & (cb >= 72.0) & (cb <= 136.0) & (cr >= 126.0) & (cr <= 182.0)
    if int(skin_m.sum()) >= max(24, int(base_mask.sum() * 0.30)):
        return skin_m
    # При сильном цветном освещении (неон/лампа) оставляем фильтр только по яркости
    lum_m = base_mask & (y >= 28.0) & (y <= 246.0)
    return lum_m if int(lum_m.sum()) >= 20 else base_mask


def _analyze_skin_cv(img_np, lms_norm, pose):
    """Объективный CV-анализ кожи по 5 анатомическим зонам (верхние щёки выше линии щетины,
    центр лба и подглазничные зоны) с компенсацией освещения и шума матрицы."""
    try:
        h, w = img_np.shape[:2]
        if w < 120 or h < 120 or len(lms_norm) < 468:
            return None
        lms_px = [(x * w, y * h) for (x, y) in lms_norm]

        # Контуры зон в порядке обхода (исключают глаза, брови, губы и зону бороды)
        roi_specs = {
            "cheek_l": [117, 118, 119, 120, 100, 205, 50, 123],
            "cheek_r": [346, 347, 348, 349, 329, 425, 280, 352],
            "forehead": [109, 10, 338, 337, 336, 9, 107, 108],
            "ue_l": [226, 25, 110, 24, 23, 22, 26, 112, 120, 119, 118, 117],
            "ue_r": [446, 255, 339, 254, 253, 252, 256, 341, 349, 348, 347, 346],
        }

        skin_stats = {}
        total_skin_px = 0
        rough_vals, blemish_vals, color_var_vals, lum_vals, noise_vals = [], [], [], [], []
        cheek_a_medians = []

        for key in ("cheek_l", "cheek_r", "forehead"):
            patch, base_m = _extract_poly_roi(img_np, lms_px, roi_specs[key])
            if patch is None:
                continue
            mask = _filter_skin_mask(patch, base_m)
            px_cnt = int(mask.sum())
            if px_cnt < 30:
                continue

            r = patch[:, :, 0]
            g = patch[:, :, 1]
            b = patch[:, :, 2]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            med_y = float(np.median(y[mask]))
            if key == "forehead" and cheek_a_medians and med_y < 42.0:
                # Тёмная чёлка на лбу — пропускаем лоб, чтобы не портить статистику кожи
                continue

            total_skin_px += px_cnt
            lum_vals.append(med_y)

            # Оценка мелкого шума сенсора vs реальный рельеф пор/высыпаний (3–9 px)
            b3 = _box_blur_2d(y, 3)
            b9 = _box_blur_2d(y, 9)
            hp_noise = y - b3
            noise_mad = float(np.median(np.abs(hp_noise[mask]))) * 1.4826
            noise_vals.append(noise_mad)

            hp_relief = b3 - b9
            relief_std = float(np.std(hp_relief[mask]))
            # Компенсируем шум камеры и нормализуем на яркость
            adj_relief = max(0.0, relief_std - noise_mad * 0.22)
            roughness = (adj_relief / max(48.0, med_y)) * 100.0

            # Хроматическая равномерность (компенсирует направленную тень через 15x15 фон)
            denom = r + g + b + 1.0
            a_ch = (r - g) / denom
            b_ch = (0.5 * (r + g) - b) / denom
            a_hp = a_ch - _box_blur_2d(a_ch, 15)
            b_hp = b_ch - _box_blur_2d(b_ch, 15)

            a_std = float(np.std(a_hp[mask]))
            b_std = float(np.std(b_hp[mask]))
            color_var = (a_std + 0.65 * b_std) * 100.0

            # Локальные красные очаги (акне/постакне) и выраженные ямки рельефа
            red_spots = a_hp[mask] > 0.022
            dark_pits = hp_relief[mask] < -max(6.2, med_y * 0.052)
            blemish_frac = float(np.mean(red_spots | dark_pits))

            rough_vals.append(roughness)
            blemish_vals.append(blemish_frac)
            color_var_vals.append(color_var)

            if key in ("cheek_l", "cheek_r"):
                cheek_a_medians.append(float(np.median(a_ch[mask])))
                skin_stats[key] = {
                    "med_y": med_y,
                    "cool": float(np.median((b - 0.5 * (r + g))[mask])),
                }

        if not rough_vals or total_skin_px < 120:
            return None

        avg_rough = float(np.median(rough_vals))
        avg_blemish = float(np.mean(blemish_vals))
        avg_cvar = float(np.median(color_var_vals))
        avg_lum = float(np.mean(lum_vals))
        avg_noise = float(np.median(noise_vals)) if noise_vals else 0.0
        cheek_diff = abs(cheek_a_medians[0] - cheek_a_medians[1]) if len(cheek_a_medians) == 2 else 0.0

        texture_score = 7.45 - max(0.0, avg_rough - 1.35) * 0.62 - avg_blemish * 36.0
        blur_suspected = avg_rough < 0.72 and avg_noise < 0.85
        if blur_suspected:
            texture_score = min(texture_score, 6.4)
        texture_score = round(max(1.8, min(7.6, texture_score)), 1)

        tone_score = 7.50 - max(0.0, (avg_cvar + cheek_diff * 35.0) - 0.90) * 1.12 - avg_blemish * 16.0
        tone_score = round(max(1.8, min(7.6, tone_score)), 1)

        # Подглазничная зона: прямое сравнение с верхней щекой на той же стороне лица
        dc_scores = []
        dc_drops = []
        for side in ("l", "r"):
            ck = skin_stats.get(f"cheek_{side}")
            if not ck:
                continue
            ue_patch, ue_m = _extract_poly_roi(img_np, lms_px, roi_specs[f"ue_{side}"])
            if ue_patch is None:
                continue
            ue_skin = _filter_skin_mask(ue_patch, ue_m)
            if int(ue_skin.sum()) < 18:
                continue
            ur, ug, ub = ue_patch[:, :, 0], ue_patch[:, :, 1], ue_patch[:, :, 2]
            uy = 0.299 * ur + 0.587 * ug + 0.114 * ub
            ue_med_y = float(np.median(uy[ue_skin]))
            ue_cool = float(np.median((ub - 0.5 * (ur + ug))[ue_skin]))

            rel_drop = (ck["med_y"] - ue_med_y) / max(35.0, ck["med_y"])
            eff_drop = max(0.0, rel_drop - 0.055)
            cool_shift = max(0.0, (ue_cool - ck["cool"]) / max(35.0, ck["med_y"]))
            dc_idx = eff_drop * 17.5 + cool_shift * 20.0
            sc = max(2.0, min(7.6, 7.25 - dc_idx * 1.42))
            dc_scores.append(sc)
            dc_drops.append(rel_drop)

        undereye_score = round(float(np.mean(dc_scores)), 1) if dc_scores else None

        # Расчёт уверенности CV-анализа (снижается в темноте, пересвете, на мелком лице и при повороте)
        conf = 1.0
        if total_skin_px < 900:
            conf *= max(0.45, total_skin_px / 900.0)
        if avg_lum < 55.0 or avg_lum > 228.0:
            conf *= 0.55
        elif avg_lum < 72.0 or avg_lum > 212.0:
            conf *= 0.80
        yaw_abs = abs(float((pose or {}).get("yaw", 0.0)))
        if yaw_abs > 18.0:
            conf *= 0.65
        elif yaw_abs > 11.0:
            conf *= 0.85
        if avg_noise > 6.5:
            conf *= 0.72
        conf = round(max(0.25, min(0.98, conf)), 2)

        notes = []
        if avg_lum < 65.0:
            notes.append("слабое освещение")
        elif avg_lum > 215.0:
            notes.append("пересвет")
        if avg_noise > 6.0:
            notes.append("заметен шум камеры (скомпенсирован)")
        if blur_suspected:
            notes.append("возможное сглаживание/блюр")
        if not notes:
            notes.append("хорошая читаемость кожи")

        return {
            "confidence": conf,
            "texture_score": texture_score,
            "tone_score": tone_score,
            "undereye_score": undereye_score,
            "blemish_pct": round(avg_blemish * 100.0, 1),
            "roughness": round(avg_rough, 2),
            "undereye_drop_pct": round(float(np.mean(dc_drops)) * 100.0, 1) if dc_drops else 0.0,
            "lighting_note": ", ".join(notes),
        }
    except Exception as err:
        log_error(f"_analyze_skin_cv error: {err}")
        return None


def _compute_precise_symmetry(rpts, bizygomatic, pose):
    """Точная 18-парная 3D-выровненная симметрия с робастной осью, компенсацией
    перспективы при небольшом повороте головы и разбивкой по зонам."""
    # Робастная срединная ось по стабильным костным точкам центра и центрам глаз
    mid_candidates = [
        rpts[9][0],
        rpts[168][0],
        rpts[6][0],
        rpts[2][0],
        rpts[0][0],
        rpts[152][0],
        (rpts[133][0] + rpts[362][0]) * 0.5,
        (rpts[33][0] + rpts[263][0]) * 0.5,
    ]
    mid_candidates.sort()
    mid_x = sum(mid_candidates[2:6]) / 4.0

    # 18 анатомических пар: (левая, правая, вес, зона, латеральная_ли)
    sym_spec = [
        (33, 263, 1.35, "eyes", False),
        (133, 362, 1.35, "eyes", False),
        (159, 386, 1.15, "eyes", False),
        (145, 374, 1.05, "eyes", False),
        (55, 285, 0.90, "brows", False),
        (105, 334, 1.00, "brows", False),
        (46, 276, 0.85, "brows", True),
        (48, 278, 1.10, "midface", False),
        (129, 358, 0.95, "midface", False),
        (61, 291, 1.15, "midface", False),
        (37, 267, 0.85, "midface", False),
        (234, 454, 1.15, "contour", True),
        (116, 345, 0.95, "contour", True),
        (172, 397, 1.15, "contour", True),
        (150, 379, 1.00, "contour", True),
        (148, 377, 0.95, "contour", False),
        (54, 284, 0.80, "contour", True),
    ]
    if len(rpts) >= 478:
        sym_spec.append((468, 473, 1.30, "eyes", False))

    # Компенсация перспективного сжатия дальней половины лица при повороте (yaw > 4°)
    yaw_abs = abs(float((pose or {}).get("yaw", 0.0)))
    lat_ratios = []
    if yaw_abs > 4.0:
        for li, ri, _, _, is_lat in sym_spec:
            if not is_lat:
                continue
            dl = abs(mid_x - rpts[li][0])
            dr = abs(rpts[ri][0] - mid_x)
            if dl > bizygomatic * 0.15 and dr > bizygomatic * 0.15:
                lat_ratios.append(dr / dl)
    persp_ratio = 1.0
    if len(lat_ratios) >= 3:
        lat_ratios.sort()
        med_r = lat_ratios[len(lat_ratios) // 2]
        # Мягко компенсируем только часть перспективного перекоса, чтобы не прятать реальную асимметрию
        blend = min(0.75, max(0.0, (yaw_abs - 4.0) / 14.0))
        persp_ratio = max(0.84, min(1.19, 1.0 + (med_r - 1.0) * blend))

    x_err_weight = max(0.65, 1.0 - max(0.0, yaw_abs - 12.0) * 0.020)

    weighted_errs = []
    zone_errs = {"eyes": [], "brows": [], "midface": [], "contour": []}

    for li, ri, w_pair, zone, is_lat in sym_spec:
        dl = abs(mid_x - rpts[li][0])
        dr = abs(rpts[ri][0] - mid_x)
        if is_lat and persp_ratio != 1.0:
            dr = dr / persp_ratio
        err_x = abs(dl - dr) / bizygomatic
        err_y = abs(rpts[li][1] - rpts[ri][1]) / bizygomatic
        err = math.hypot(err_x * x_err_weight, err_y * 1.12)
        weighted_errs.append((err, w_pair))
        zone_errs[zone].append(err)

    # Усечённое взвешенное среднее: отбрасываем 2 крайних выброса (например, прикрытый волосами висок/угол)
    weighted_errs.sort(key=lambda item: item[0])
    trimmed = weighted_errs[:-2] if len(weighted_errs) > 8 else weighted_errs
    w_tot = sum(w for _, w in trimmed)
    mean_err = sum(e * w for e, w in trimmed) / max(1e-6, w_tot)

    symmetry_pct = max(72.0, min(98.2, 100.0 - mean_err * 440.0))

    zone_pcts = {}
    for z_name, z_list in zone_errs.items():
        if z_list:
            z_mean = sum(z_list) / len(z_list)
            zone_pcts[z_name] = round(max(70.0, min(98.5, 100.0 - z_mean * 430.0)), 1)

    if symmetry_pct >= 94.5:
        sym_status, sym_tone = "Идеал", "green"
    elif symmetry_pct >= 89.5:
        sym_status, sym_tone = "В норме", "blue"
    elif symmetry_pct >= 84.0:
        sym_status, sym_tone = "Умеренная", "amber"
    else:
        sym_status, sym_tone = "Асимметрия", "red"

    return round(symmetry_pct, 1), sym_status, sym_tone, zone_pcts


def analyze_face_geometry(image_bytes, gender="m"):
    if np is None or mp is None:
        return None
    try:
        with io.BytesIO(image_bytes) as bio, Image.open(bio) as pil_img:
            rgb_img = pil_img.convert("RGB")
            w, h = rgb_img.size
            img_np = np.array(rgb_img)
    except Exception as e:
        log_error(f"analyze_face_geometry open error: {e}")
        return None

    lms_raw, transform_matrix = _detect_face_landmarks(img_np)
    if not lms_raw or len(lms_raw) < 468:
        return None

    lms_3d = _expand_landmarks_to_500(lms_raw)
    lms_norm = [(x, y) for (x, y, _) in lms_3d]

    aligned = _align_landmarks_3d(lms_3d, w, h, transform_matrix=transform_matrix)
    if not aligned:
        return None
    rpts, re_c, le_c, pose = aligned

    if abs(pose["yaw"]) > 34.0:
        return None

    ipd = abs(le_c[0] - re_c[0])
    bizygomatic = abs(rpts[454][0] - rpts[234][0])
    if ipd < 5 or bizygomatic < 15:
        return None

    eye_line_y = (re_c[1] + le_c[1]) * 0.5
    upper_lip_y = rpts[0][1]
    subnasale_y = rpts[2][1]
    lower_lip_y = rpts[17][1]
    chin_y = rpts[152][1]
    glabella_y = rpts[9][1]
    hairline_y = rpts[483][1] if len(rpts) >= 500 else rpts[10][1]

    r_brow_low_y = (rpts[52][1] + rpts[65][1]) * 0.5
    l_brow_low_y = (rpts[282][1] + rpts[295][1]) * 0.5
    upper_eyelid_y = (rpts[159][1] + rpts[386][1]) * 0.5

    midface_ratio = ipd / max(1.0, upper_lip_y - eye_line_y)
    fwhr = bizygomatic / max(1.0, upper_lip_y - upper_eyelid_y)

    r_tilt = math.degrees(math.atan2(rpts[133][1] - rpts[33][1], max(1.0, rpts[133][0] - rpts[33][0])))
    l_tilt = math.degrees(math.atan2(rpts[362][1] - rpts[263][1], max(1.0, rpts[263][0] - rpts[362][0])))
    canthal_tilt = (r_tilt + l_tilt) * 0.5

    esr = ipd / bizygomatic
    chin_philtrum = max(1.0, chin_y - lower_lip_y) / max(1.0, upper_lip_y - subnasale_y)
    mid_to_lower = max(1.0, subnasale_y - glabella_y) / max(1.0, chin_y - subnasale_y)

    nose_w = abs(rpts[278][0] - rpts[48][0])
    nose_intercanthal = nose_w / max(1.0, abs(rpts[362][0] - rpts[133][0]))

    mouth_w = max(1.0, abs(rpts[291][0] - rpts[61][0]))
    nose_mouth = nose_w / mouth_w
    lip_fullness = max(1.0, lower_lip_y - upper_lip_y) / mouth_w

    eye_w = max(1.0, (abs(rpts[133][0] - rpts[33][0]) + abs(rpts[263][0] - rpts[362][0])) * 0.5)
    r_lid_ref_y = rpts[27][1] * 0.72 + rpts[159][1] * 0.28
    l_lid_ref_y = rpts[257][1] * 0.72 + rpts[386][1] * 0.28
    brow_to_eye = ((max(0.0, r_lid_ref_y - r_brow_low_y) + max(0.0, l_lid_ref_y - l_brow_low_y)) * 0.5) / eye_w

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

    symmetry_pct, sym_status, sym_tone, sym_zones = _compute_precise_symmetry(
        rpts, bizygomatic, pose
    )
    skin_cv = _analyze_skin_cv(img_np, lms_norm, pose)

    forehead_w = abs(rpts[284][0] - rpts[54][0])
    jaw_w = abs(rpts[397][0] - rpts[172][0])
    face_h = max(1.0, chin_y - hairline_y)
    face_shape = _classify_face_shape(forehead_w, bizygomatic, jaw_w, face_h)
    jaw_to_cheek = round(jaw_w / bizygomatic, 3)
    upper_to_mid = round(max(1.0, glabella_y - hairline_y) / max(1.0, subnasale_y - glabella_y), 3)
    prop_score = compute_geometry_biometric_score(
        metrics,
        symmetry_pct,
        jaw_to_cheek=jaw_to_cheek,
        upper_to_mid=upper_to_mid,
        gender=gender,
    )

    xs = [p[0] for p in lms_norm]
    ys = [p[1] for p in lms_norm]
    face_bbox = (min(xs), min(ys), max(xs), max(ys))

    return {
        "source": "mediapipe",
        "points_count": len(lms_norm),
        "metrics": metrics,
        "prop_score": prop_score,
        "symmetry_pct": symmetry_pct,
        "symmetry_status": sym_status,
        "symmetry_tone": sym_tone,
        "symmetry_zones": sym_zones,
        "skin_cv": skin_cv,
        "face_shape": face_shape,
        "jaw_to_cheek": jaw_to_cheek,
        "upper_to_mid": upper_to_mid,
        "face_bbox": face_bbox,
        "landmarks_norm": lms_norm,
        "pose": pose,
    }


def _normalize_visual_status(raw_status):
    s = (raw_status or "").strip().lower()
    if "идеал" in s and "далек" not in s and "близк" not in s:
        return "Идеал", "green"
    if "близк" in s:
        return "Близко к идеалу", "green"
    if "норм" in s or "выше" in s:
        return "В норме", "blue"
    if "зон" in s or "рост" in s or "ниже" in s:
        return "Зона роста", "amber"
    if "далек" in s or "асимм" in s:
        return "Далеко от идеала", "red"
    return "В норме", "blue"


def extract_visual_geometry(text, gender="m"):
    metrics = []
    for name, norm in get_visual_prop_specs(gender):
        pat = rf"(?im)^\s*(?:PROP\s*\|\s*)?{re.escape(name)}\s*(?:\||:)\s*(.+)$"
        m = re.search(pat, text)
        if m:
            raw_val = m.group(1).strip().strip("[]")
            status, tone = _normalize_visual_status(raw_val)
            metrics.append({
                "name": name,
                "norm": norm,
                "value": None,
                "display": "",
                "status": status,
                "tone": tone,
            })

    if len(metrics) < 5:
        return None

    m_shape = re.search(r"(?im)^\s*Форма\s+лица\s*[:|]\s*([А-Яа-яЁё\- ]+)", text)
    face_shape = m_shape.group(1).strip().capitalize()[:24] if m_shape else ""

    m_sym = re.search(r"(?im)^\s*Симметрия\s*[:|]\s*(\d{2,3})\s*%?", text)
    sym_pct = max(70.0, min(97.0, float(m_sym.group(1)))) if m_sym else 90.0

    if sym_pct >= 95.0:
        sym_status, sym_tone = "Идеал", "green"
    elif sym_pct >= 89.0:
        sym_status, sym_tone = "В норме", "blue"
    elif sym_pct >= 83.0:
        sym_status, sym_tone = "Умеренная", "amber"
    else:
        sym_status, sym_tone = "Асимметрия", "red"

    return {
        "source": "visual",
        "points_count": 0,
        "metrics": metrics,
        "symmetry_pct": round(sym_pct, 1),
        "symmetry_status": sym_status,
        "symmetry_tone": sym_tone,
        "face_shape": face_shape,
        "face_bbox": None,
        "landmarks_norm": None,
    }

    lines.append(f"- Выровненная 18-парная 3D-симметрия по всему лицу: {geom['symmetry_pct']:.1f}% [{geom.get('symmetry_status', '')}]")
    sz = geom.get("symmetry_zones") or {}
    if sz:
        lines.append(
            f"  (глаза: {sz.get('eyes', 0):.0f}%, брови: {sz.get('brows', 0):.0f}%, "
            f"нос/рот: {sz.get('midface', 0):.0f}%, контур скул и челюсти: {sz.get('contour', 0):.0f}%)"
        )
    lines.append(f"- Форма лица: {geom['face_shape']}")
    if geom.get("prop_score") is not None:
        lines.append(f"- Объективный индекс 2D-пропорций по {pts_cnt} точкам: {geom['prop_score']:.1f}/8")
    scv = geom.get("skin_cv")
    if scv:
        ue_str = f"{scv['undereye_score']:.1f}/8 (перепад яркости {scv['undereye_drop_pct']:+.1f}%)" if scv.get("undereye_score") is not None else "визуально"
        lines.append(
            f"- Объективный CV-анализ кожи (уверенность {int(scv['confidence'] * 100)}%, {scv['lighting_note']}): "
            f"текстура ~{scv['texture_score']:.1f}/8 (очаги/неровности {scv['blemish_pct']:.1f}%), "
            f"тон ~{scv['tone_score']:.1f}/8, тёмные круги ~{ue_str}"
        )
    if geom.get("pose"):
        p = geom["pose"]
        lines.append(
            f"- Поворот головы на фото (скомпенсирован в замерах): "
            f"yaw {p['yaw']:+.1f}°, pitch {p['pitch']:+.1f}°, roll {p['roll']:+.1f}°"
        )
    lines.append(
        "ВАЖНОЕ ПРАВИЛО ОЦЕНКИ (В ОБЕ СТОРОНЫ): "
        "1) НЕ завышай обычные лица: ровные 2D-цифры и чистая кожа БЕЗ реального 3D-рельефа скул, глубокой посадки глаз и чёткой челюсти — это 3.6–4.9, не 5.5+. "
        "2) НЕ занижай сильную анатомию: если на фото реально выраженная 3D-костная структура (высокие острые скулы, глубокие hunter/модельные глаза, чёткий угол челюсти, сильная гармония), "
        "ЧЕСТНО ставь 6.3–7.8, опираясь на анатомию и замеры 500 точек."
    )
    return "\n".join(lines)


_FONT_CACHE = {}
_FONT_LOCK = threading.Lock()
_RESOLVED_FONTS = None

_FONT_REGULAR_CANDIDATES = [
    os.path.join(os.getcwd(), "fonts", "DejaVuSans.ttf"),
    os.path.join(os.getcwd(), "fonts", "Roboto-Regular.ttf"),
    "/system/fonts/Roboto-Regular.ttf",
    "/system/fonts/Roboto-Medium.ttf",
    "/system/fonts/NotoSans-Regular.ttf",
    "/system/fonts/DroidSans.ttf",
    "/data/data/com.termux/files/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]

_FONT_BOLD_CANDIDATES = [
    os.path.join(os.getcwd(), "fonts", "DejaVuSans-Bold.ttf"),
    os.path.join(os.getcwd(), "fonts", "Roboto-Bold.ttf"),
    "/system/fonts/Roboto-Bold.ttf",
    "/system/fonts/Roboto-Medium.ttf",
    "/system/fonts/NotoSans-Bold.ttf",
    "/system/fonts/DroidSans-Bold.ttf",
    "/data/data/com.termux/files/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]


def _font_supports_cyrillic(path):
    if not path or not os.path.isfile(path):
        return False
    try:
        font = ImageFont.truetype(path, size=24)
        missing_mask = bytes(font.getmask("\u0378"))
        for ch in ("А", "Ж", "Я"):
            ch_mask = bytes(font.getmask(ch))
            if not ch_mask or ch_mask == missing_mask:
                return False
        return True
    except Exception:
        return False


def _scan_system_cyrillic_fonts():
    reg_found, bold_found = None, None
    search_dirs = [
        "/system/fonts",
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        os.path.join(os.getcwd(), "fonts"),
    ]
    preferred_names = ("roboto", "noto", "dejavu", "inter", "liberation", "ubuntu", "droid", "sans")
    for base in search_dirs:
        if not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            for fname in sorted(files):
                low = fname.lower()
                if not low.endswith((".ttf", ".otf")):
                    continue
                if any(bad in low for bad in ("emoji", "mono", "italic", "condensed", "thin", "light", "clock")):
                    continue
                if not any(pref in low for pref in preferred_names):
                    continue
                full_path = os.path.join(root, fname)
                if not _font_supports_cyrillic(full_path):
                    continue
                if "bold" in low or "medium" in low:
                    if not bold_found:
                        bold_found = full_path
                else:
                    if not reg_found:
                        reg_found = full_path
                if reg_found and bold_found:
                    return reg_found, bold_found
    return reg_found, bold_found


def _ensure_font_paths():
    global _RESOLVED_FONTS
    if _RESOLVED_FONTS is not None:
        return _RESOLVED_FONTS

    reg = next((p for p in _FONT_REGULAR_CANDIDATES if _font_supports_cyrillic(p)), None)
    bold = next((p for p in _FONT_BOLD_CANDIDATES if _font_supports_cyrillic(p)), None)

    if not reg or not bold:
        s_reg, s_bold = _scan_system_cyrillic_fonts()
        reg = reg or s_reg
        bold = bold or s_bold

    if not reg or not bold:
        fonts_dir = os.path.join(os.getcwd(), "fonts")
        os.makedirs(fonts_dir, exist_ok=True)
        download_sources = {
            "DejaVuSans.ttf": [
                "https://cdn.jsdelivr.net/npm/dejavu-fonts-ttf@2.37.3/ttf/DejaVuSans.ttf",
                "https://raw.githubusercontent.com/googlefonts/roboto/main/src/hinted/Roboto-Regular.ttf",
            ],
            "DejaVuSans-Bold.ttf": [
                "https://cdn.jsdelivr.net/npm/dejavu-fonts-ttf@2.37.3/ttf/DejaVuSans-Bold.ttf",
                "https://raw.githubusercontent.com/googlefonts/roboto/main/src/hinted/Roboto-Bold.ttf",
            ],
        }
        for fname, urls in download_sources.items():
            target = os.path.join(fonts_dir, fname)
            if _font_supports_cyrillic(target):
                continue
            for url in urls:
                try:
                    r = requests.get(url, timeout=15)
                    if r.status_code == 200 and len(r.content) > 40000:
                        with open(target, "wb") as f:
                            f.write(r.content)
                        if _font_supports_cyrillic(target):
                            break
                        try:
                            os.remove(target)
                        except OSError:
                            pass
                except Exception as e:
                    log_error(f"Не удалось скачать шрифт {fname}: {e}")

        reg = reg or next((p for p in _FONT_REGULAR_CANDIDATES if _font_supports_cyrillic(p)), None)
        bold = bold or next((p for p in _FONT_BOLD_CANDIDATES if _font_supports_cyrillic(p)), None)

    if reg or bold:
        _RESOLVED_FONTS = (reg or bold, bold or reg)
        print(f"[Fonts] Используются шрифты: regular={_RESOLVED_FONTS[0]}, bold={_RESOLVED_FONTS[1]}")
        return _RESOLVED_FONTS

    log_error("Не найден ни один кириллический TTF-шрифт!")
    return None, None


def _get_font(size, bold=False):
    key = (size, bold)
    with _FONT_LOCK:
        if key in _FONT_CACHE:
            return _FONT_CACHE[key]
        reg_path, bold_path = _ensure_font_paths()
        path = bold_path if bold else reg_path
        try:
            if path:
                font = ImageFont.truetype(path, size=size)
            else:
                try:
                    font = ImageFont.load_default(size=size)
                except TypeError:
                    font = ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
        _FONT_CACHE[key] = font
        return font


def _tone_colors(tone):
    if tone == "green":
        return (16, 52, 40, 255), (26, 94, 68, 255), (52, 211, 153, 255)
    if tone == "blue":
        return (20, 41, 74, 255), (38, 79, 138, 255), (96, 165, 250, 255)
    if tone == "amber":
        return (56, 40, 18, 255), (104, 73, 28, 255), (251, 191, 36, 255)
    return (58, 24, 30, 255), (112, 42, 52, 255), (248, 113, 113, 255)


def _calc_percentile(score):
    z = (score - 3.95) / 0.95
    pct = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100.0
    return max(1, min(99, int(round(pct))))


def _wrap_text_px(draw, text, font, max_width, max_lines=2):
    words = text.split()
    lines = []
    cur = ""
    truncated = False
    for word in words:
        candidate = f"{cur} {word}".strip()
        if draw.textlength(candidate, font=font) <= max_width:
            cur = candidate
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
        ell = "…"
        while last and draw.textlength(last + ell, font=font) > max_width:
            last = last[:-1].rstrip(" ,.;:-")
        lines[-1] = (last + ell) if last else ell
    return lines


def _draw_card_box(draw, xy, radius=20, fill=(17, 20, 28, 255), outline=(30, 36, 51, 255)):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=1)


def _draw_pill_badge(draw, x, y, w, h, text, tone="green", font_size=12):
    bg, border, fg = _tone_colors(tone)
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=bg, outline=border, width=1)
    font = _get_font(font_size, bold=True)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = x + (w - tw) / 2
    ty = y + (h - th) / 2 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=fg)


def _draw_ring_gauge(draw, cx, cy, radius, ratio, center_text, label_text, accent=(76, 141, 255, 255)):
    ratio = max(0.0, min(1.0, ratio))
    bbox = (cx - radius, cy - radius, cx + radius, cy + radius)
    draw.arc(bbox, start=0, end=360, fill=(30, 38, 56, 255), width=7)
    if ratio > 0.01:
        end_deg = -90 + int(360 * ratio)
        draw.arc(bbox, start=-90, end=end_deg, fill=accent, width=7)

    f_val = _get_font(19 if len(center_text) <= 5 else 15, bold=True)
    vb = draw.textbbox((0, 0), center_text, font=f_val)
    vw, vh = vb[2] - vb[0], vb[3] - vb[1]
    draw.text((cx - vw / 2, cy - vh / 2 - vb[1]), center_text, font=f_val, fill=(243, 244, 246, 255))

    f_lbl = _get_font(13, bold=False)
    lb = draw.textbbox((0, 0), label_text, font=f_lbl)
    lw = lb[2] - lb[0]
    draw.text((cx - lw / 2, cy + radius + 12), label_text, font=f_lbl, fill=(139, 149, 169, 255))


def _draw_radar_chart(base_img, cx, cy, radius, items):
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    n = len(items)
    if n < 3:
        return base_img

    for frac in (0.33, 0.66, 1.0):
        ring_pts = []
        for i in range(n):
            ang = -math.pi / 2 + 2 * math.pi * i / n
            ring_pts.append((cx + radius * frac * math.cos(ang), cy + radius * frac * math.sin(ang)))
        odraw.polygon(ring_pts, outline=(36, 45, 66, 200))

    f_lbl = _get_font(12, bold=False)
    data_pts = []
    for i, (label, val) in enumerate(items):
        ang = -math.pi / 2 + 2 * math.pi * i / n
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        odraw.line((cx, cy, cx + radius * cos_a, cy + radius * sin_a), fill=(36, 45, 66, 180), width=1)

        frac = max(0.12, min(1.0, val / 8.0))
        data_pts.append((cx + radius * frac * cos_a, cy + radius * frac * sin_a))

        lb = odraw.textbbox((0, 0), label, font=f_lbl)
        lw, lh = lb[2] - lb[0], lb[3] - lb[1]
        lx = cx + (radius + 14) * cos_a
        ly = cy + (radius + 16) * sin_a

        if cos_a < -0.35:
            tx = lx - lw
        elif cos_a > 0.35:
            tx = lx
        else:
            tx = lx - lw / 2
        ty = ly - lh / 2 - lb[1]
        odraw.text((tx, ty), label, font=f_lbl, fill=(148, 163, 184, 255))

    odraw.polygon(data_pts, fill=(76, 141, 255, 72), outline=(96, 165, 250, 235))
    for px, py in data_pts:
        odraw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(147, 197, 253, 255))

    return Image.alpha_composite(base_img, overlay)


_FACE_CONTOUR_CHAINS = [
    [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33],
    [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398, 362],
    [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    [168, 6, 197, 195, 5, 4, 1, 19, 94, 2],
    [48, 115, 220, 45, 4, 275, 440, 344, 278],
    [98, 97, 2, 326, 327],
    [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61],
    [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78],
    [162, 21, 478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 251, 389],
    [489, 490, 491, 492, 493, 494, 495],
    [469, 470, 471, 472, 469],
    [474, 475, 476, 477, 474],
]

_FACE_KEY_ANCHORS = (
    483, 10, 152, 234, 454, 172, 397, 33, 133, 362, 263,
    468, 473, 159, 386, 52, 65, 282, 295, 168, 1, 2, 48, 278,
    0, 17, 61, 291, 496, 497, 498, 499,
)


def _build_mesh_edges_fast(mapped, edge_max):
    n_pts = len(mapped)
    edge_max_sq = edge_max * edge_max
    drawn_edges = set()

    if np is not None and n_pts > 5:
        pts_arr = np.asarray(mapped, dtype=np.float32)
        diff = pts_arr[:, None, :] - pts_arr[None, :, :]
        d2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
        np.fill_diagonal(d2, np.inf)
        k = min(5, n_pts - 1)
        nearest_idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
        for i in range(n_pts):
            row_d2 = d2[i]
            for j in nearest_idx[i]:
                j_int = int(j)
                if row_d2[j_int] <= edge_max_sq:
                    edge = (i, j_int) if i < j_int else (j_int, i)
                    drawn_edges.add(edge)
        return drawn_edges

    for i in range(n_pts):
        x1p, y1p = mapped[i]
        neighbors = []
        for j in range(n_pts):
            if i == j:
                continue
            dx = x1p - mapped[j][0]
            if abs(dx) > edge_max:
                continue
            dy = y1p - mapped[j][1]
            if abs(dy) > edge_max:
                continue
            d2_val = dx * dx + dy * dy
            if d2_val <= edge_max_sq:
                neighbors.append((d2_val, j))
        neighbors.sort(key=lambda item: item[0])
        for _, j in neighbors[:5]:
            edge = (i, j) if i < j else (j, i)
            drawn_edges.add(edge)
    return drawn_edges


def _crop_portrait_with_mesh(image_bytes, target_size, geom=None):
    with io.BytesIO(image_bytes) as bio, Image.open(bio) as src:
        img = src.convert("RGBA")
        w, h = img.size

        if geom and geom.get("face_bbox"):
            x0, y0, x1, y1 = geom["face_bbox"]
            fcx = (x0 + x1) * 0.5 * w
            fcy = (y0 + y1) * 0.48 * h
            face_span = max((x1 - x0) * w, (y1 - y0) * h)
            side = min(w, h, max(face_span * 1.85, min(w, h) * 0.55))
        else:
            fcx, fcy = w * 0.5, h * 0.45
            side = min(w, h)

        left = max(0, min(w - side, fcx - side * 0.5))
        top = max(0, min(h - side, fcy - side * 0.48))
        crop_box = (int(left), int(top), int(left + side), int(top + side))
        cropped = img.crop(crop_box).resize((target_size, target_size), Image.Resampling.LANCZOS)

        if geom and geom.get("landmarks_norm"):
            mesh_layer = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
            mdraw = ImageDraw.Draw(mesh_layer)
            scale_x = target_size / max(1.0, (crop_box[2] - crop_box[0]))
            scale_y = target_size / max(1.0, (crop_box[3] - crop_box[1]))

            mapped = [
                ((nx * w - crop_box[0]) * scale_x, (ny * h - crop_box[1]) * scale_y)
                for nx, ny in geom["landmarks_norm"][:500]
            ]
            n_pts = len(mapped)
            face_px_w = abs(mapped[454][0] - mapped[234][0]) if n_pts > 454 else target_size * 0.45
            edge_max = max(9.0, face_px_w * 0.135)

            for i, j in _build_mesh_edges_fast(mapped, edge_max):
                mdraw.line(
                    (mapped[i][0], mapped[i][1], mapped[j][0], mapped[j][1]),
                    fill=(86, 165, 255, 52),
                    width=1,
                )

            for chain in _FACE_CONTOUR_CHAINS:
                if max(chain) < n_pts:
                    poly = [mapped[idx] for idx in chain]
                    mdraw.line(poly, fill=(110, 185, 255, 138), width=1)

            for px, py in mapped[::2]:
                mdraw.ellipse((px - 1.0, py - 1.0, px + 1.0, py + 1.0), fill=(175, 220, 255, 175))

            for idx in _FACE_KEY_ANCHORS:
                if idx < n_pts:
                    px, py = mapped[idx]
                    mdraw.ellipse((px - 1.8, py - 1.8, px + 1.8, py + 1.8), fill=(215, 240, 255, 235))

            cropped = Image.alpha_composite(cropped, mesh_layer)

        mask = Image.new("L", (target_size, target_size), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, target_size, target_size), radius=16, fill=255)
        out = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
        out.paste(cropped, (0, 0), mask)
        return out


def render_front_report_card(
    image_bytes,
    params_dict,
    final_score,
    category,
    verdict,
    geom,
    bot_username=None,
    gender="m",
):
    cfg = get_gender_config(gender)
    W, H = 1080, 1360
    canvas = Image.new("RGBA", (W, H), (9, 11, 16, 255))
    draw = ImageDraw.Draw(canvas)

    f_brand = _get_font(22, bold=True)
    f_sub = _get_font(15, bold=False)
    draw.text((34, 28), "ADONIS PSL", font=f_brand, fill=(243, 244, 246, 255))
    badge_w = int(draw.textlength(cfg["badge"], font=_get_font(11, bold=True))) + 28
    _draw_pill_badge(draw, 192, 28, max(132, badge_w), 26, cfg["badge"], tone="blue", font_size=11)

    wm = f"@{bot_username}" if bot_username else "ADONIS PSL BOT"
    wm_w = draw.textlength(wm, font=f_sub)
    draw.text((W - 34 - wm_w, 32), wm, font=f_sub, fill=(100, 116, 139, 255))

    _draw_card_box(draw, (32, 80, 412, 460))
    portrait = _crop_portrait_with_mesh(image_bytes, 356, geom=geom)
    canvas.alpha_composite(portrait, (44, 92))
    draw = ImageDraw.Draw(canvas)

    if geom and geom.get("face_shape"):
        shape_txt = geom["face_shape"]
        f_shape = _get_font(14, bold=True)
        sw = int(draw.textlength(shape_txt, font=f_shape)) + 28
        draw.rounded_rectangle(
            (58, 404, 58 + sw, 434),
            radius=15, fill=(10, 14, 22, 215), outline=(56, 70, 96, 220), width=1,
        )
        draw.text((72, 410), shape_txt, font=f_shape, fill=(241, 245, 249, 255))

    _draw_card_box(draw, (432, 80, 1048, 460))
    f_sec = _get_font(13, bold=True)
    draw.text((458, 100), "ОБЩАЯ ОЦЕНКА", font=f_sec, fill=(139, 149, 169, 255))

    f_big = _get_font(58, bold=True)
    f_slash = _get_font(26, bold=False)
    score_str = f"{final_score:.1f}"
    draw.text((458, 118), score_str, font=f_big, fill=(248, 250, 252, 255))
    score_w = draw.textlength(score_str, font=f_big)
    draw.text((462 + score_w, 146), "/8", font=f_slash, fill=(100, 116, 139, 255))

    cat_font = _get_font(16, bold=True)
    cat_w = int(draw.textlength(category.upper(), font=cat_font)) + 34
    cat_x = int(462 + score_w + 54)
    _draw_pill_badge(draw, min(cat_x, 1024 - cat_w), 136, cat_w, 34, category.upper(), tone="blue", font_size=15)

    pct = _calc_percentile(final_score)
    draw.text((458, 192), f"Выше, чем у {pct} из 100", font=_get_font(15, bold=True), fill=(96, 165, 250, 255))

    param_count = len(cfg["param_rules"])
    verdict_text = verdict or f"Объективный индекс рассчитан по {param_count} ключевым параметрам внешности."
    f_verd = _get_font(15, bold=False)
    for idx, line in enumerate(_wrap_text_px(draw, verdict_text, f_verd, max_width=560, max_lines=2)):
        draw.text((458, 220 + idx * 22), line, font=f_verd, fill=(203, 213, 225, 255))

    draw.line((458, 278, 1022, 278), fill=(30, 36, 51, 255), width=1)

    skin_vals = [params_dict[k] for k in ("Текстура кожи", "Тон кожи", "Тёмные круги") if k in params_dict]
    skin_avg = sum(skin_vals) / len(skin_vals) if skin_vals else final_score
    harmony_val = params_dict.get("Гармония", final_score)
    sym_label = f"{geom['symmetry_pct']:.0f}%" if geom else "—"
    sym_ratio = geom["symmetry_pct"] / 100.0 if geom else 0.0

    _draw_ring_gauge(draw, 545, 354, 42, sym_ratio, sym_label, "Симметрия", accent=(76, 141, 255, 255))
    _draw_ring_gauge(draw, 740, 354, 42, skin_avg / 8.0, f"{skin_avg:.1f}", "Состояние кожи", accent=(56, 189, 248, 255))
    _draw_ring_gauge(draw, 935, 354, 42, harmony_val / 8.0, f"{harmony_val:.1f}", "Гармония черт", accent=(129, 140, 248, 255))

    _draw_card_box(draw, (32, 480, 516, 1304))
    draw.text((56, 502), "ОЦЕНКИ ПО ЧЕРТАМ", font=f_sec, fill=(139, 149, 169, 255))

    ordered_keys = cfg["ordered_card_keys"]
    f_row, f_num = _get_font(16, bold=False), _get_font(16, bold=True)
    y_cursor = 540
    row_step = 57 if len(ordered_keys) >= 13 else 62

    for key in ordered_keys:
        if key == "__SYMMETRY__":
            draw.text((56, y_cursor), "Симметрия", font=f_row, fill=(226, 232, 240, 255))
            if geom:
                draw.text((238, y_cursor), f"{geom['symmetry_pct']:.0f}%", font=f_num, fill=(96, 165, 250, 255))
                _draw_pill_badge(draw, 306, y_cursor - 2, 184, 26, geom["symmetry_status"], tone=geom["symmetry_tone"], font_size=12)
            else:
                _draw_pill_badge(draw, 306, y_cursor - 2, 184, 26, "По фото анфас", tone="blue", font_size=12)
            y_cursor += row_step
            continue

        val = params_dict.get(key, final_score)
        draw.text((56, y_cursor), key, font=f_row, fill=(226, 232, 240, 255))
        draw.text((242, y_cursor), f"{val:.1f}", font=f_num, fill=(96, 165, 250, 255))

        bar_x0, bar_x1 = 306, 490
        draw.rounded_rectangle((bar_x0, y_cursor + 6, bar_x1, y_cursor + 15), radius=5, fill=(28, 35, 51, 255))
        fill_w = max(8, int((bar_x1 - bar_x0) * (val / 8.0)))
        bar_color = (52, 211, 153, 255) if val >= 5.5 else (76, 141, 255, 255)
        draw.rounded_rectangle((bar_x0, y_cursor + 6, bar_x0 + fill_w, y_cursor + 15), radius=5, fill=bar_color)
        y_cursor += row_step

    _draw_card_box(draw, (536, 480, 1048, 1038))
    pts_cnt = geom.get("points_count", 500) if geom else 500
    prop_title = f"ПРОПОРЦИИ ({pts_cnt} ТОЧЕК)" if (geom and geom.get("source") == "mediapipe") else "ПРОПОРЦИИ"
    draw.text((560, 502), prop_title, font=f_sec, fill=(139, 149, 169, 255))

    if geom and geom.get("metrics"):
        f_mname, f_mnorm, f_mval = _get_font(14, bold=True), _get_font(11, bold=False), _get_font(15, bold=True)
        py = 534
        for m in geom["metrics"]:
            draw.text((560, py), m["name"], font=f_mname, fill=(226, 232, 240, 255))
            draw.text((560, py + 19), m["norm"], font=f_mnorm, fill=(100, 116, 139, 255))
            if m.get("display"):
                vw = draw.textlength(m["display"], font=f_mval)
                draw.text((854 - vw, py + 7), m["display"], font=f_mval, fill=(241, 245, 249, 255))
            _draw_pill_badge(draw, 870, py + 5, 156, 25, m["status"], tone=m["tone"], font_size=11)
            py += 49
    else:
        f_empty = _get_font(15, bold=False)
        for idx, line in enumerate(_wrap_text_px(
            draw,
            "Точные геометрические замеры недоступны для этого кадра. Отправь чёткое фото анфас без сильного поворота головы.",
            f_empty, max_width=440, max_lines=3,
        )):
            draw.text((560, 720 + idx * 24), line, font=f_empty, fill=(148, 163, 184, 255))

    _draw_card_box(draw, (536, 1058, 1048, 1304))
    draw.text((560, 1076), "ГАРМОНИЯ", font=f_sec, fill=(139, 149, 169, 255))
    radar_items = [
        ("Глаза", params_dict.get("Глаза", final_score)),
        ("Брови", params_dict.get("Брови", final_score)),
        ("Губы", params_dict.get("Губы", final_score)),
        ("Нос", params_dict.get("Нос", final_score)),
        ("Пропорции", params_dict.get("Пропорции", final_score)),
        ("Скулы", params_dict.get("Скулы", final_score)),
        ("Подбородок", params_dict.get("Подбородок", final_score)),
        ("Кожа", skin_avg),
    ]
    canvas = _draw_radar_chart(canvas, 792, 1188, 72, radar_items)
    draw = ImageDraw.Draw(canvas)

    footer = f"ADONIS PSL  •  BIOMETRIC FACE ANALYSIS  •  {wm}"
    f_foot = _get_font(13, bold=False)
    fw = draw.textlength(footer, font=f_foot)
    draw.text(((W - fw) / 2, 1324), footer, font=f_foot, fill=(71, 85, 105, 255))

    with io.BytesIO() as out_buf:
        canvas.convert("RGB").save(out_buf, format="JPEG", quality=92, subsampling=0)
        return out_buf.getvalue()


def _profile_param_status(val):
    if val >= 6.5:
        return "Идеал", "green"
    if val >= 5.5:
        return "Сильно", "green"
    if val >= 4.4:
        return "В норме", "blue"
    if val >= 3.4:
        return "Зона роста", "amber"
    return "Слабо", "red"


def render_profile_report_card(image_bytes, profile_data, bot_username=None, gender="m"):
    cfg = get_gender_config(gender)
    W, H = 1080, 860
    canvas = Image.new("RGBA", (W, H), (9, 11, 16, 255))
    draw = ImageDraw.Draw(canvas)

    f_brand = _get_font(22, bold=True)
    f_sub = _get_font(15, bold=False)
    f_sec = _get_font(13, bold=True)
    draw.text((34, 26), "ADONIS PSL", font=f_brand, fill=(243, 244, 246, 255))
    p_badge = cfg["profile_badge"]
    p_badge_w = int(draw.textlength(p_badge, font=_get_font(11, bold=True))) + 28
    _draw_pill_badge(draw, 192, 26, max(152, p_badge_w), 26, p_badge, tone="blue", font_size=11)

    wm = f"@{bot_username}" if bot_username else "ADONIS PSL BOT"
    wm_w = draw.textlength(wm, font=f_sub)
    draw.text((W - 34 - wm_w, 30), wm, font=f_sub, fill=(100, 116, 139, 255))

    _draw_card_box(draw, (32, 76, 1048, 294))
    thumb = _crop_portrait_with_mesh(image_bytes, 182, geom=None)
    canvas.alpha_composite(thumb, (52, 94))
    draw = ImageDraw.Draw(canvas)

    score = profile_data["overall_score"]
    category = profile_data["category"]
    draw.text((262, 96), "ОЦЕНКА БОКОВОГО ПРОФИЛЯ", font=f_sec, fill=(139, 149, 169, 255))

    f_pbig = _get_font(56, bold=True)
    f_slash = _get_font(26, bold=False)
    s_txt = f"{score:.1f}"
    draw.text((262, 118), s_txt, font=f_pbig, fill=(248, 250, 252, 255))
    s_w = draw.textlength(s_txt, font=f_pbig)
    draw.text((266 + s_w, 146), "/8", font=f_slash, fill=(100, 116, 139, 255))

    cat_font = _get_font(15, bold=True)
    cat_w = int(draw.textlength(category.upper(), font=cat_font)) + 32
    _draw_pill_badge(draw, int(266 + s_w + 54), 136, cat_w, 32, category.upper(), tone="blue", font_size=14)

    verdict = profile_data.get("verdict") or "Структурная оценка костного каркаса, проекций и баланса профиля."
    f_verd = _get_font(15, bold=False)
    for idx, line in enumerate(_wrap_text_px(draw, verdict, f_verd, max_width=750, max_lines=2)):
        draw.text((262, 200 + idx * 24), line, font=f_verd, fill=(195, 206, 222, 255))

    _draw_card_box(draw, (32, 316, 1048, 796))
    draw.text((58, 338), "СТРУКТУРНЫЙ РАЗБОР ПРОФИЛЯ", font=f_sec, fill=(139, 149, 169, 255))

    f_row = _get_font(17, bold=True)
    f_num = _get_font(18, bold=True)
    sy = 382
    step = 66

    for item in profile_data["params"]:
        label = item["name"]
        val = item["score"]
        status = item["status"]
        tone = item["tone"]

        draw.text((58, sy), label, font=f_row, fill=(235, 240, 248, 255))
        draw.text((374, sy), f"{val:.1f}/8", font=f_num, fill=(96, 165, 250, 255))

        bar_x0, bar_x1 = 456, 826
        draw.rounded_rectangle((bar_x0, sy + 7, bar_x1, sy + 18), radius=6, fill=(28, 35, 51, 255))
        fill_w = max(10, int((bar_x1 - bar_x0) * (val / 8.0)))
        bar_col = (52, 211, 153, 255) if val >= 5.5 else ((76, 141, 255, 255) if val >= 4.4 else (251, 191, 36, 255))
        draw.rounded_rectangle((bar_x0, sy + 7, bar_x0 + fill_w, sy + 18), radius=6, fill=bar_col)

        _draw_pill_badge(draw, 850, sy - 2, 168, 30, status, tone=tone, font_size=13)
        sy += step

    footer = f"ADONIS PSL  •  SIDE PROFILE STRUCTURAL ANALYSIS  •  {wm}"
    f_foot = _get_font(13, bold=False)
    fw = draw.textlength(footer, font=f_foot)
    draw.text(((W - fw) / 2, 818), footer, font=f_foot, fill=(71, 85, 105, 255))

    with io.BytesIO() as out_buf:
        canvas.convert("RGB").save(out_buf, format="JPEG", quality=92, subsampling=0)
        return out_buf.getvalue()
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
        conn.cursor().execute("UPDATE users SET is_adult = 1 WHERE user_id = ?", (user_id,))


def format_geometry_for_prompt(geom):
    if not geom or geom.get("source") != "mediapipe":
        return ""
    pts_cnt = geom.get("points_count", 500)
    lines = [
        f"ТОЧНЫЕ ГЕОМЕТРИЧЕСКИЕ ЗАМЕРЫ (MediaPipe {pts_cnt} точек, 3D-выравнивание с охватом лба и челюсти):"
    ]
    for m in geom.get("metrics") or []:
        lines.append(f"- {m['name']}: {m['display']} ({m['norm']}) -> [{m['status']}]")
    if geom.get("upper_to_mid") is not None:
        lines.append(f"- Верхняя треть (лоб) к средней трети: {geom['upper_to_mid']:.3f} (норма 0.90–1.10)")
    if geom.get("jaw_to_cheek") is not None:
        lines.append(f"- Бигониальный индекс (челюсть к скулам): {geom['jaw_to_cheek']:.3f}")
    lines.append(
        f"- Выровненная 18-парная 3D-симметрия по всему лицу: "
        f"{geom['symmetry_pct']:.1f}% [{geom.get('symmetry_status', '')}]"
    )
    sz = geom.get("symmetry_zones") or {}
    if sz:
        lines.append(
            f"  (глаза: {sz.get('eyes', 0):.0f}%, брови: {sz.get('brows', 0):.0f}%, "
            f"нос/рот: {sz.get('midface', 0):.0f}%, контур скул и челюсти: {sz.get('contour', 0):.0f}%)"
        )
    lines.append(f"- Форма лица: {geom.get('face_shape', '')}")
    if geom.get("prop_score") is not None:
        lines.append(f"- Объективный индекс 2D-пропорций по {pts_cnt} точкам: {geom['prop_score']:.1f}/8")
    scv = geom.get("skin_cv")
    if scv:
        ue_str = (
            f"{scv['undereye_score']:.1f}/8 (перепад яркости {scv['undereye_drop_pct']:+.1f}%)"
            if scv.get("undereye_score") is not None
            else "визуально"
        )
        lines.append(
            f"- Объективный CV-анализ кожи (уверенность {int(scv['confidence'] * 100)}%, {scv['lighting_note']}): "
            f"текстура ~{scv['texture_score']:.1f}/8 (очаги/неровности {scv['blemish_pct']:.1f}%), "
            f"тон ~{scv['tone_score']:.1f}/8, тёмные круги ~{ue_str}"
        )
    if geom.get("pose"):
        p = geom["pose"]
        lines.append(
            f"- Поворот головы на фото (скомпенсирован в замерах): "
            f"yaw {p['yaw']:+.1f}°, pitch {p['pitch']:+.1f}°, roll {p['roll']:+.1f}°"
        )
    lines.append(
        "ВАЖНОЕ ПРАВИЛО ОЦЕНКИ (В ОБЕ СТОРОНЫ): "
        "1) НЕ завышай обычные лица: ровные 2D-цифры и чистая кожа БЕЗ реального 3D-рельефа скул, глубокой посадки глаз и чёткой челюсти — это 3.6–4.9, не 5.5+. "
        "2) НЕ занижай сильную анатомию: если на фото реально выраженная 3D-костная структура (высокие острые скулы, глубокие hunter/модельные глаза, чёткий угол челюсти, сильная гармония), "
        "ЧЕСТНО ставь 6.3–7.8, опираясь на анатомию и замеры 500 точек."
    )
    return "\n".join(lines)


def _extract_param_score(text, patterns):
# ... existing code ...
        # Привязываем «Пропорции» к реальному 500-точечному замеру на чистом анфасе (без сильного поворота)
        if geom and geom.get("source") == "mediapipe" and geom.get("prop_score") is not None:
            pose = geom.get("pose") or {}
            if abs(float(pose.get("yaw", 0.0))) <= 12.0 and abs(float(pose.get("pitch", 0.0))) <= 12.0:
                geo_p = float(geom["prop_score"])
                if "Пропорции" in params:
                    params["Пропорции"] = round(
                        max(1.0, min(8.0, params["Пропорции"] * 0.65 + geo_p * 0.35)),
                        1,
                    )

        # Объективная CV-коррекция оценок кожи (защита от ложных штрафов за освещение/шум камеры)
        skin_cv = (geom or {}).get("skin_cv")
        if skin_cv and float(skin_cv.get("confidence", 0.0)) >= 0.40:
            conf = float(skin_cv["confidence"])
            w_tex = min(0.32, 0.34 * conf)
            w_tone = min(0.30, 0.32 * conf)
            w_ue = min(0.28, 0.30 * conf)
            if "Текстура кожи" in params and skin_cv.get("texture_score") is not None:
                params["Текстура кожи"] = round(
                    max(1.0, min(8.0, params["Текстура кожи"] * (1.0 - w_tex) + float(skin_cv["texture_score"]) * w_tex)),
                    1,
                )
            if "Тон кожи" in params and skin_cv.get("tone_score") is not None:
                params["Тон кожи"] = round(
                    max(1.0, min(8.0, params["Тон кожи"] * (1.0 - w_tone) + float(skin_cv["tone_score"]) * w_tone)),
                    1,
                )
            if "Тёмные круги" in params and skin_cv.get("undereye_score") is not None:
                params["Тёмные круги"] = round(
                    max(1.0, min(8.0, params["Тёмные круги"] * (1.0 - w_ue) + float(skin_cv["undereye_score"]) * w_ue)),
                    1,
                )

        ordered = [(label, params[label]) for label, _ in cfg["param_rules"] if label in params]
# ... existing code ...
def setup_bot_commands():
    default_commands = [
        BotCommand("start", "Главное меню"),
        BotCommand("buy", "Тарифы и сканы"),
        BotCommand("ref", "Пригласить друзей (PRO)"),
        BotCommand("scale", "Шкала PSL 1.0–8.0"),
        BotCommand("paysupport", "Поддержка"),
    ]
    mod_commands = default_commands + [
        BotCommand("admin", "Панель и команды модератора"),
        BotCommand("pro", "Список PRO по источникам"),
    ]
    admin_commands = default_commands + [
        BotCommand("admin", "Админ-панель и шпаргалка"),
        BotCommand("plans", "Управление тарифами"),
        BotCommand("mods", "Управление модераторами"),
        BotCommand("pro", "Список PRO по источникам"),
        BotCommand("model", "Сменить модель Gemini"),
        BotCommand("backup", "Скачать бэкап БД"),
        BotCommand("restore", "Восстановить БД из файла"),
    ]
    try:
        bot.set_my_commands(default_commands, scope=BotCommandScopeDefault())
        for admin_id in ADMIN_IDS:
            try:
                bot.set_my_commands(admin_commands, scope=BotCommandScopeChat(chat_id=admin_id))
            except Exception:
                pass
        for mod_id in list(_moderators):
            if mod_id not in ADMIN_IDS:
                try:
                    bot.set_my_commands(mod_commands, scope=BotCommandScopeChat(chat_id=mod_id))
                except Exception:
                    pass
    except Exception as e:
        log_error(f"Не удалось выставить меню команд: {e}")


def format_user_status_short(user_id):
    free_limit, pro_tier, pro_until, _ = get_user_access(user_id)
    if is_admin(user_id):
        return "👑 <b>Владелец</b> • без лимитов"
    mod_prefix = "🛡 <b>Модератор</b> • " if is_moderator(user_id) else ""
    extra_str = f" (+{free_limit} доп.)" if free_limit > 0 else ""
    daily_lim = get_user_pro_daily_limit(user_id, pro_tier)
    if pro_tier == 2:
        left = get_pro_remaining_today(user_id, pro_tier)
        return f"{mod_prefix}💎 <b>PRO Навсегда</b> • сегодня {left}/{daily_lim}{extra_str}"
    if pro_tier == 1:
        left = get_pro_remaining_today(user_id, pro_tier)
        until_str = format_datetime_from_ts(pro_until) if (pro_until > 0 and (pro_until - time.time()) < 86400 * 2) else (format_date_from_ts(pro_until) if pro_until > 0 else "—")
        return f"{mod_prefix}👑 <b>PRO до {until_str}</b> • сегодня {left}/{daily_lim}{extra_str}"
    if pro_tier == 3:
        left = get_pro_remaining_today(user_id, pro_tier)
        until_str = format_date_from_ts(pro_until) if pro_until > 0 else "—"
        return f"{mod_prefix}✨ <b>PRO Неделя до {until_str}</b> • сегодня {left}/{daily_lim}{extra_str}"
    return f"{mod_prefix}⚡ <b>Базовый</b> • доступно сканов: <b>{free_limit}</b>"
# ... existing code ...
def fulfill_crypto_payment(invoice_id, invoice_data=None, notify_user=True):
    resolved = mark_crypto_invoice_paid(invoice_id)
    if not resolved:
        return False, ""
    user_id, plan_id, promo_code, rub_amount = resolved
    plan = get_plan_any(plan_id)
    if not plan:
        return False, ""
# ... existing code ...
def build_main_menu_view(user_id):
    free_limit, pro_tier, _, _ = get_user_access(user_id)
    status_line = format_user_status_short(user_id)
    scans_cnt, best_score, _, _, _, _, last_score, prev_score = get_user_profile_stats(user_id)
    g = get_user_gender(user_id)
    cfg = get_gender_config(g)
    best_line = f" • Лучший: <b>{best_score:.1f}/8</b>" if best_score > 0 else ""
    delta_line = ""
    if last_score > 0 and prev_score > 0:
        d_txt = format_score_delta(round(last_score - prev_score, 1))
        if d_txt:
            delta_line = f"\nПоследний скан: <b>{last_score:.1f}/8</b> ({d_txt})"

    promo_code, discount_pct = get_user_active_discount(user_id)
    promo_hint = (
        f"\n🎁 Активна скидка <b>-{discount_pct}%</b> (<code>{html.escape(promo_code)}</code>)"
        if promo_code
        else ""
    )

    sub_hint = ""
    if (
        not is_admin(user_id)
        and pro_tier == 0
        and free_limit <= 0
        and is_channel_bonus_enabled()
        and not is_channel_bonus_claimed(user_id)
    ):
        sub_hint = (
            f"\n\n🎁 <b>Бонус +{CHANNEL_SUB_BONUS} бесплатный скан:</b> "
            "подпишись на канал кнопкой ниже."
        )

    text = (
        "<b>ADONIS PSL • Биометрия лица</b>\n\n"
        f"<blockquote>{status_line}\n"
        f"Шкала: <b>{cfg['label_short']}</b> • Сканов: <b>{scans_cnt}</b>{best_line}"
        f"{delta_line}{promo_hint}</blockquote>\n\n"
        "📸 Отправь фото лица прямо в чат или выбери режим ниже — "
        "анализ по <b>500 точкам</b> (точная 3D-симметрия и кожа), профиль PRO или <b>Баттл 1 на 1</b>."
        f"{sub_hint}"
    )

    markup = InlineKeyboardMarkup(row_width=2)
    markup.add(
        InlineKeyboardButton("📸 Анализ анфас", callback_data="scan_front_tip"),
        InlineKeyboardButton("📐 Профиль PRO", callback_data="profile_scan"),
    )
    markup.add(
        InlineKeyboardButton("⚔️ Баттл 1 на 1", callback_data="battle_start"),
        InlineKeyboardButton("👤 Мой профиль", callback_data="my_profile"),
    )
    markup.add(
        InlineKeyboardButton("💎 Тарифы и сканы", callback_data="buy_menu"),
        InlineKeyboardButton("🎁 Промокод", callback_data="enter_promo"),
    )
    markup.add(
        InlineKeyboardButton("🤝 Пригласить друзей", callback_data="get_ref"),
        InlineKeyboardButton("📖 Шкала PSL", callback_data="psl_scale"),
    )
    if is_channel_bonus_enabled() and not is_channel_bonus_claimed(user_id):
        markup.add(
            InlineKeyboardButton(f"📢 +{CHANNEL_SUB_BONUS} скан за канал", callback_data="channel_bonus"),
            InlineKeyboardButton("🆘 Поддержка", callback_data="support_menu"),
        )
    else:
        markup.add(InlineKeyboardButton("🆘 Поддержка", callback_data="support_menu"))

    if is_admin(user_id):
        markup.add(InlineKeyboardButton("👑 Админ-панель", callback_data="staff_panel"))
    elif is_moderator(user_id):
        markup.add(InlineKeyboardButton("🛡 Панель модератора", callback_data="staff_panel"))
    return text, markup
# ... existing code ...
def build_buy_menu_view(user_id=None):
    promo_code, discount_pct = get_user_active_discount(user_id) if user_id is not None else ("", 0)
    promo_banner = (
        f"🎁 <b>Активна скидка -{discount_pct}%</b> по промокоду <code>{html.escape(promo_code)}</code>!\n\n"
        if promo_code
        else ""
    )

    pack_lines = []
    pro_lines = []
    has_crypto = crypto_client.is_enabled()

    with _plans_lock:
        current_plans = list(PLANS.items())

    for plan_id, plan in current_plans:
        pr = get_plan_pricing(plan_id, user_id=user_id)
        if has_crypto:
            if pr["discount_pct"] > 0:
                price_txt = (
                    f"<s>{pr['orig_stars']} ⭐</s> <b>{pr['stars']} ⭐</b> • "
                    f"<s>{pr['orig_rub']} ₽</s> <b>{pr['rub']} ₽</b>"
                )
            else:
                price_txt = f"<b>{pr['stars']} ⭐</b> • <b>{pr['rub']} ₽</b>"
        else:
            if pr["discount_pct"] > 0:
                price_txt = f"<s>{pr['orig_stars']} ⭐</s> <b>{pr['stars']} ⭐</b>"
            else:
                price_txt = f"<b>{pr['stars']} ⭐</b>"

        ptype = plan.get("type", "pack")
        if ptype == "pack":
            badge = " <i>(выгоднее)</i>" if plan_id == "pack15" else ""
            pack_lines.append(f"• <b>{html.escape(plan['title'])}</b> — {price_txt}{badge}")
        else:
            dl = int(plan.get("daily_limit") or 0)
            if not dl:
                dl = PRO_LIFE_DAILY_LIMIT if ptype == "pro_life" else (PRO7_DAILY_LIMIT if ptype == "pro7" else PRO30_DAILY_LIMIT)
            tag = " <i>(выгода 3x)</i>" if plan_id == "pro180" else ""
            pro_lines.append(
                f"• <b>{html.escape(plan['title'])}</b> — {price_txt}{tag}\n"
                f"  <i>до {dl} сканов/день • профиль • план роста • приоритет</i>"
            )

    sections = []
    if pack_lines:
        sections.append("<b>⚡ Пакеты сканов (не сгорают):</b>\n<blockquote>" + "\n".join(pack_lines) + "</blockquote>")
    if pro_lines:
        sections.append("<b>👑 PRO-подписки:</b>\n<blockquote>" + "\n".join(pro_lines) + "</blockquote>")

    pay_note = (
        "Оплата через <b>Telegram Stars</b> и <b>@CryptoBot</b> (USDT, TON и др.) активируется автоматически."
        if has_crypto
        else "Оплата через <b>Telegram Stars</b> активируется мгновенно."
    )

    body_txt = "\n\n".join(sections) if sections else "<i>Активные тарифы временно отсутствуют.</i>"
    text = f"<b>💎 Тарифы и сканы</b>\n\n{promo_banner}{body_txt}\n\n{pay_note}"

    markup = InlineKeyboardMarkup(row_width=1)
    for plan_id, plan in current_plans:
        pr = get_plan_pricing(plan_id, user_id=user_id)
        disc_tag = f" (-{pr['discount_pct']}%)" if pr["discount_pct"] > 0 else ""
        btn_price = f"{pr['stars']} ⭐ / {pr['rub']} ₽" if has_crypto else f"{pr['stars']} ⭐"
        markup.add(
            InlineKeyboardButton(
                f"{plan['title']} — {btn_price}{disc_tag}",
                callback_data=f"plan_{plan_id}",
            )
        )
    markup.add(
        InlineKeyboardButton("🎁 Ввести промокод", callback_data="enter_promo"),
        InlineKeyboardButton("⬅️ Назад в меню", callback_data="main_menu"),
    )
    return text, markup


def build_crypto_invoice_view(plan_id, invoice_id, rub_amount, pay_url, expires_at, promo_code="", discount_pct=0):
    plan = get_plan_any(plan_id) or {"title": plan_id}
# ... existing code ...
def get_admin_help_text():
    return (
        "<b>👑 Команды владельца (через точку)</b>\n\n"
        "<b>💎 Тарифы:</b>\n"
        "<blockquote>"
        "• <code>. тарифы</code> (или <code>/plans</code>) — список всех тарифов\n"
        "• <code>. добавить тариф id тип зв руб Название [лимит/д]</code>\n"
        "  <i>Типы: 5сканов / 12ч / 7д / 30д / навсегда</i>\n"
        "  <i>Пример:</i> <code>. добавить тариф pro14 14д 220 400 ⚡ PRO 14 дней 12/д</code>\n"
        "• <code>. цена pack5 50 100</code> — изменить цену (звёзды и рубли)\n"
        "• <code>. тариф выкл id</code> / <code>. тариф вкл id</code> — скрыть/показать\n"
        "• <code>. удалить тариф id</code> | <code>. сбросить тарифы</code>"
        "</blockquote>\n\n"
        "<b>🎁 Промокоды (любые):</b>\n"
        "<blockquote>"
        "• <code>. создать промокод НАГРАДА КОД [лимит] [срок]</code>\n"
        "  <i>Награда:</i> <code>20%</code> | <code>5сканов</code> | <code>30м</code> | <code>2ч</code> | "
        "<code>3д</code> | <code>1нед</code> | <code>навсегда</code> | <code>тариф:pro7</code>\n"
        "  <i>Пример:</i> <code>. создать промокод 12ч VIP12 20 24ч</code>\n"
        "• <code>. выдать промокод @user КОД</code> — сразу активировать юзеру\n"
        "• <code>. промокоды</code> | <code>. удалить промокод КОД</code>"
        "</blockquote>\n\n"
        "<b>🛡 Модераторы и юзеры:</b>\n"
        "<blockquote>"
        "• <code>. модераторы</code> (или <code>/mods</code>) — список модераторов\n"
        "• <code>. добавить модератора @user</code> / <code>. снять модератора @user</code>\n"
        "• <code>. выдать сканы @user 10</code> / <code>. забрать сканы @user 5</code>\n"
        "• <code>. выдать премиум @user 2ч/7д/30/навсегда</code> / <code>. забрать премиум @user</code>\n"
        "• <code>. выдать всем 1</code> / <code>. забрать у всех 1/все</code> / <code>. забрать стартовый</code>\n"
        "• <code>. бан @user</code> / <code>. разбан @user</code> | <code>. инфо @user</code>"
        "</blockquote>\n\n"
        "<b>⚙️ Система и аналитика:</b>\n"
        "<blockquote>"
        "• <code>. стата</code> | <code>. про [фильтр]</code> | <code>. юзеры [15]</code>\n"
        "• <code>. модель [имя]</code> | <code>. рассылка</code> | <code>. очистить кэш</code>\n"
        "• <code>. бэкап</code> | <code>. восстановить</code>"
        "</blockquote>"
    )


def get_mod_help_text():
    return (
        "<b>🛡 Команды модератора (через точку)</b>\n\n"
        "<blockquote>"
        "• <code>. стата</code> — сводка по боту\n"
        "• <code>. про [фильтр]</code> (или <code>/pro</code>) — список PRO по источникам\n"
        "• <code>. юзеры [15]</code> — последние пользователи\n"
        "• <code>. инфо @user</code> — досье пользователя\n"
        "• <code>. промокоды</code> — список активных промокодов\n"
        "• <code>. бан @user</code> / <code>. разбан @user</code> — блокировка юзеров\n"
        "• <code>. выдать сканы @user 5</code> / <code>. забрать сканы @user 5</code>\n"
        "• <code>. выдать премиум @user 2ч/7д/30</code> — выдать срочный PRO\n"
        "• <code>. забрать премиум @user</code> — снять PRO\n"
        "• <code>. админ</code> — эта шпаргалка"
        "</blockquote>\n\n"
        "Вместо <code>@user</code> можно указывать числовой <code>ID</code>."
    )


def build_staff_panel_view(user_id):
    owner = is_admin(user_id)
    role_title = "👑 Админ-панель" if owner else "🛡 Панель модератора"
    text = (
        f"<b>{role_title}</b>\n\n"
        "Быстрое управление ботом в один клик — выбери нужный раздел ниже:"
    )
    markup = InlineKeyboardMarkup(row_width=2)
    markup.add(
        InlineKeyboardButton("📊 Статистика", callback_data="staff_stats"),
        InlineKeyboardButton("👑 Список PRO", callback_data="staff_pro"),
    )
    markup.add(
        InlineKeyboardButton("🎁 Промокоды", callback_data="staff_promos"),
        InlineKeyboardButton("📖 Все команды", callback_data="staff_help"),
    )
    if owner:
        markup.add(
            InlineKeyboardButton("💎 Тарифы", callback_data="staff_plans"),
            InlineKeyboardButton("🛡 Модераторы", callback_data="staff_mods"),
        )
        markup.add(
            InlineKeyboardButton("🤖 Модель Gemini", callback_data="staff_models"),
            InlineKeyboardButton("💾 Бэкап БД", callback_data="staff_backup"),
        )
        markup.add(InlineKeyboardButton("📢 Новая рассылка", callback_data="staff_broadcast"))
    markup.add(InlineKeyboardButton("⬅️ Главное меню", callback_data="main_menu"))
    return text, markup


def build_plans_admin_view():
    all_p = get_all_plans_db()
    lines = []
    for pid, p in all_p.items():
        icon = "✅" if p.get("is_active", 1) else "🙈"
        ptype = p["type"]
        if ptype == "pack":
            meta = f"{p['amount']} сканов"
        elif ptype == "pro_life":
            dl = p["daily_limit"] or PRO_LIFE_DAILY_LIMIT
            meta = f"навсегда ({dl}/д)"
        elif ptype == "pro_hours":
            dl = p["daily_limit"] or PRO30_DAILY_LIMIT
            meta = f"{p['amount']}ч ({dl}/д)"
        else:
            dl = p["daily_limit"] or (PRO7_DAILY_LIMIT if ptype == "pro7" else PRO30_DAILY_LIMIT)
            meta = f"{p['amount']}д ({dl}/д)"
        lines.append(
            f"{icon} <code>{html.escape(pid)}</code> — <b>{html.escape(p['title'])}</b>\n"
            f"   {p['stars']} ⭐ / {p['rub']} ₽ • {meta}"
        )

    body = "\n".join(lines) if lines else "Тарифов нет."
    text = (
        "<b>💎 Управление тарифами</b>\n\n"
        f"<blockquote>{body}</blockquote>\n\n"
        "<b>Команды:</b>\n"
        "• <code>. цена pack5 50 100</code>\n"
        "• <code>. добавить тариф id тип зв руб Название [12/д]</code>\n"
        "• <code>. тариф выкл id</code> / <code>. тариф вкл id</code>\n"
        "• <code>. удалить тариф id</code> | <code>. сбросить тарифы</code>"
    )
    markup = InlineKeyboardMarkup(row_width=2)
    markup.add(
        InlineKeyboardButton("🔄 Обновить", callback_data="staff_plans"),
        InlineKeyboardButton("⬅️ В панель", callback_data="staff_panel"),
    )
    return text, markup


def build_mods_admin_view():
    rows = list_moderators_db()
    if rows:
        lines = []
        for uid, uname, fname, _ in rows:
            tag = f"@{uname}" if uname else (fname or str(uid))
            lines.append(f"• 🛡 <code>{uid}</code> ({html.escape(tag[:24])})")
        body = "\n".join(lines)
    else:
        body = "Модераторов пока нет."

    text = (
        f"<b>🛡 Модераторы ({len(rows)})</b>\n\n"
        f"<blockquote>{body}</blockquote>\n\n"
        "Назначить: <code>. добавить модератора @user</code>\n"
        "Снять: <code>. снять модератора @user</code>"
    )
    markup = InlineKeyboardMarkup(row_width=2)
    markup.add(
        InlineKeyboardButton("🔄 Обновить", callback_data="staff_mods"),
        InlineKeyboardButton("⬅️ В панель", callback_data="staff_panel"),
    )
    return text, markup
# ... existing code ...
    src_counts = {
        "pro7": 0,
        "pro30": 0,
        "pro180": 0,
        "pro_life": 0,
        "custom": 0,
        "ref": 0,
        "promo": 0,
        "admin": 0,
    }
    all_plan_ids = set(get_all_plans_db().keys()) | set(DEFAULT_PLANS.keys())
    for src, _, cnt in pro_src_rows:
        if src in src_counts:
            src_counts[src] += cnt
        elif src in all_plan_ids:
            src_counts["custom"] += cnt
        else:
            src_counts["admin"] += cnt

    mp_status = "✅ активен" if is_mediapipe_available() else "⚠️ визуальный режим"
    cb_status = (
        ("✅ тестнет" if CRYPTOBOT_TESTNET else "✅ активен")
        if crypto_client.is_enabled()
        else "⚪ выключен"
    )
    models_str = ", ".join(get_active_models())
    mods_cnt = len(_moderators)
    custom_part = f" / каст. <b>{src_counts['custom']}</b>" if src_counts["custom"] > 0 else ""
    return (
        "<b>📊 Статистика ADONIS PSL</b>\n\n"
        "<blockquote>"
        f"Пользователей: <b>{total}</b> (новых сегодня: <b>+{new_today}</b>) | Модераторов: <b>{mods_cnt}</b>\n"
        f"PRO (срочный): <b>{pro_timed_cnt}</b> | PRO Навсегда: <b>{pro_life_cnt}</b> | Бан: <b>{banned_cnt}</b>\n"
        f"PRO источники: 💳 нед. <b>{src_counts['pro7']}</b> / мес. <b>{src_counts['pro30']}</b> / "
        f"6м <b>{src_counts['pro180']}</b> / ∞ <b>{src_counts['pro_life']}</b>{custom_part} | "
        f"🤝 друзья <b>{src_counts['ref']}</b> | 🎁 промо <b>{src_counts['promo']}</b> | 👑 адм. <b>{src_counts['admin']}</b>\n"
        f"Всего сканов: <b>{total_scans}</b> (сегодня: <b>+{scans_today}</b>) | Рефералов: <b>{total_refs}</b>\n"
        f"Stars: <b>{stars_cnt}</b> ({stars_sum} ⭐) | CryptoBot: <b>{crypto_cnt}</b> ({crypto_sum} ₽)\n"
        f"Архив карт: <b>{legacy_card_cnt}</b> | CryptoBot: <b>{cb_status}</b>\n"
        f"Очередь: <b>{_scan_queue.qsize()}</b> | Кэш фото: <b>{cached}/{PHOTO_CACHE_LIMIT}</b> | Промо: <b>{active_promos}</b>\n"
        f"Тарифов активно: <b>{len(PLANS)}</b> | Модели: <code>{html.escape(models_str)}</code>\n"
        f"MediaPipe 500 точек + CV кожи: <b>{mp_status}</b>\n"
        f"БД: <code>{html.escape(DB_PATH)}</code>"
        "</blockquote>"
    )


def build_user_dossier_text(target_id):
    free_limit, pro_tier, pro_until, is_adult = get_user_access(target_id)
    scans_cnt, best_score, ref_count, uname, fname, banned, last_score, prev_score = get_user_profile_stats(target_id)
    pending_refs = get_pending_referrals_count(target_id)
    g_label = get_gender_config(get_user_gender(target_id))["label_short"]
    pro_source = get_user_pro_source(target_id) if pro_tier > 0 else ""
    daily_lim = get_user_pro_daily_limit(target_id, pro_tier)

    extra_str = f" + {free_limit} доп." if free_limit > 0 else ""
    if pro_tier == 2:
        tier_str = f"💎 PRO Навсегда (сегодня {get_pro_remaining_today(target_id, pro_tier)}/{daily_lim}{extra_str})"
    elif pro_tier == 1:
        tier_str = f"👑 PRO до {format_datetime_from_ts(pro_until)} (сегодня {get_pro_remaining_today(target_id, pro_tier)}/{daily_lim}{extra_str})"
    elif pro_tier == 3:
        tier_str = f"✨ PRO Неделя до {format_datetime_from_ts(pro_until)} (сегодня {get_pro_remaining_today(target_id, pro_tier)}/{daily_lim}{extra_str})"
    else:
        tier_str = f"⚡ Базовый (сканов: {free_limit})"

    source_line = f"\nИсточник PRO: <b>{format_pro_source(pro_source, pro_tier)}</b>" if pro_tier > 0 else ""
    pending_part = f" (ожидают скан: {pending_refs})" if pending_refs > 0 else ""
    role_str = "👑 Владелец" if is_admin(target_id) else ("🛡 Модератор" if is_moderator(target_id) else "👤 Пользователь")

    uname_str = f"@{uname}" if uname else "нет"
    ban_str = "⛔ Забанен" if banned else "✅ Активен"
    best_str = f"{best_score:.1f}/8" if best_score > 0 else "—"
    last_str = f"{last_score:.1f}/8" if last_score > 0 else "—"
    if last_score > 0 and prev_score > 0:
        d = round(last_score - prev_score, 1)
        last_str += f" ({d:+.1f})"

    return (
        "<b>🗂 Досье пользователя</b>\n\n"
        "<blockquote>"
        f"ID: <code>{target_id}</code> | Роль: <b>{role_str}</b>\n"
        f"Username: {html.escape(uname_str)}\n"
        f"Имя: {html.escape(fname or '—')}\n"
        f"Статус: {ban_str} | 18+: {'да' if is_adult else 'нет'} | Шкала: {g_label}\n"
        f"Тариф: {tier_str}{source_line}\n"
        f"Сканов всего: <b>{scans_cnt}</b> | Лучший: <b>{best_str}</b> | Последний: <b>{last_str}</b>\n"
        f"Рефералов: <b>{ref_count}</b>{pending_part}"
        "</blockquote>"
    )
# ... existing code ...
    all_plan_ids = set(get_all_plans_db().keys()) | set(DEFAULT_PLANS.keys())
    paid_sources = all_plan_ids | {"pro7", "pro30", "pro180", "pro_life"}
    filter_map = {
        "": (None, "Все активные PRO"),
        "все": (None, "Все активные PRO"),
        "all": (None, "Все активные PRO"),
        "друзья": ({"ref"}, "PRO за приглашение друзей"),
        "реф": ({"ref"}, "PRO за приглашение друзей"),
        "реферал": ({"ref"}, "PRO за приглашение друзей"),
        "ref": ({"ref"}, "PRO за приглашение друзей"),
        "неделя": ({"pro7"}, "Куплен PRO на неделю"),
        "нед": ({"pro7"}, "Куплен PRO на неделю"),
        "7": ({"pro7"}, "Куплен PRO на неделю"),
        "pro7": ({"pro7"}, "Куплен PRO на неделю"),
        "месяц": ({"pro30"}, "Куплен PRO на месяц"),
        "мес": ({"pro30"}, "Куплен PRO на месяц"),
        "30": ({"pro30"}, "Куплен PRO на месяц"),
        "pro30": ({"pro30"}, "Куплен PRO на месяц"),
        "6мес": ({"pro180"}, "Куплен PRO на 6 месяцев"),
        "полгода": ({"pro180"}, "Куплен PRO на 6 месяцев"),
        "180": ({"pro180"}, "Куплен PRO на 6 месяцев"),
        "pro180": ({"pro180"}, "Куплен PRO на 6 месяцев"),
        "навсегда": ({"pro_life"}, "Куплен PRO Навсегда"),
        "life": ({"pro_life"}, "Куплен PRO Навсегда"),
        "pro_life": ({"pro_life"}, "Куплен PRO Навсегда"),
        "купленные": (paid_sources, "Все купленные PRO"),
        "куплено": (paid_sources, "Все купленные PRO"),
        "платные": (paid_sources, "Все купленные PRO"),
        "paid": (paid_sources, "Все купленные PRO"),
        "промо": ({"promo"}, "PRO по промокоду"),
        "promo": ({"promo"}, "PRO по промокоду"),
        "админ": ({"admin"}, "PRO выдан админом"),
        "admin": ({"admin"}, "PRO выдан админом"),
    }
    if flt not in filter_map:
        return (
            "⚠️ Неизвестный фильтр.\n"
            "Доступно: <code>. про</code>, <code>. про друзья</code>, <code>. про неделя</code>, "
            "<code>. про месяц</code>, <code>. про 6мес</code>, <code>. про навсегда</code>, "
            "<code>. про купленные</code>, <code>. про промо</code>, <code>. про админ</code>"
        )

    allowed_sources, title_label = filter_map[flt]

    with db_conn() as conn:
        c = conn.cursor()
        c.execute(
            """
            SELECT user_id, COALESCE(username, ''), COALESCE(first_name, ''),
                   COALESCE(pro_tier, 0), COALESCE(pro_until, 0),
                   LOWER(COALESCE(pro_source, '')), COALESCE(referrals_count, 0)
            FROM users
            WHERE COALESCE(pro_tier, 0) = 2
               OR (COALESCE(pro_tier, 0) IN (1, 3) AND COALESCE(pro_until, 0) > ?)
            ORDER BY
                CASE LOWER(COALESCE(pro_source, ''))
                    WHEN 'pro_life' THEN 1
                    WHEN 'pro180' THEN 2
                    WHEN 'pro30' THEN 3
                    WHEN 'pro7' THEN 4
                    WHEN 'ref' THEN 5
                    WHEN 'promo' THEN 6
                    ELSE 7
                END,
                pro_until DESC,
                user_id DESC
            """,
            (now,),
        )
        rows = c.fetchall()

    counts = {
        "pro7": 0,
        "pro30": 0,
        "pro180": 0,
        "pro_life": 0,
        "custom": 0,
        "ref": 0,
        "promo": 0,
        "admin": 0,
    }
    filtered = []
    for uid, uname, fname, ptier, puntil, raw_src, rcnt in rows:
        if raw_src in counts:
            src = raw_src
            counts[src] += 1
        elif raw_src in paid_sources:
            src = raw_src
            counts["custom"] += 1
        else:
            src = "admin"
            counts["admin"] += 1
        if allowed_sources is None or src in allowed_sources:
            filtered.append((uid, uname, fname, ptier, puntil, src, rcnt))

    paid_total = counts["pro7"] + counts["pro30"] + counts["pro180"] + counts["pro_life"] + counts["custom"]
# ... existing code ...
@bot.message_handler(commands=["admin"])
def cmd_admin_slash(message):
    uid = message.from_user.id
    if is_admin(uid):
        text, markup = build_staff_panel_view(uid)
        bot.reply_to(message, f"{text}\n\n{get_admin_help_text()}", parse_mode="HTML", reply_markup=markup)
    elif is_moderator(uid):
        text, markup = build_staff_panel_view(uid)
        bot.reply_to(message, f"{text}\n\n{get_mod_help_text()}", parse_mode="HTML", reply_markup=markup)


@bot.message_handler(commands=["plans"])
def cmd_plans_slash(message):
    if not is_admin(message.from_user.id):
        return
    text, markup = build_plans_admin_view()
    bot.reply_to(message, text, parse_mode="HTML", reply_markup=markup)


@bot.message_handler(commands=["mods"])
def cmd_mods_slash(message):
    if not is_admin(message.from_user.id):
        return
    text, markup = build_mods_admin_view()
    bot.reply_to(message, text, parse_mode="HTML", reply_markup=markup)
# ... existing code ...
@bot.message_handler(commands=["stats"])
def cmd_stats_slash(message):
    if is_staff(message.from_user.id):
        bot.reply_to(message, get_bot_stats_text(), parse_mode="HTML")


@bot.message_handler(commands=["pro"])
def cmd_pro_slash(message):
    if not is_staff(message.from_user.id):
        return
    parts = (message.text or "").split(maxsplit=1)
    flt = parts[1].strip() if len(parts) > 1 else ""
    bot.reply_to(message, build_pro_list_text(flt), parse_mode="HTML")


def _parse_plan_type_token(tok):
    s = (tok or "").strip().lower()
    m_sc = re.fullmatch(r"(\d{1,4})(?:скан(?:а|ов)?|scans?|s)", s)
    if m_sc:
        val = int(m_sc.group(1))
        return ("pack", val) if 1 <= val <= 5000 else (None, 0)
    if s in ("навсегда", "life", "forever", "pro_life"):
        return "pro_life", 0
    m_hr = re.fullmatch(r"(\d{1,4})(?:ч|час|часа|часов|h|hr)", s)
    if m_hr:
        val = int(m_hr.group(1))
        return ("pro_hours", val) if 1 <= val <= 8760 else (None, 0)
    m_dy = re.fullmatch(r"(\d{1,4})(?:д|дн|дня|дней|d|day|days|pro|про)", s)
    if m_dy:
        val = int(m_dy.group(1))
        if 1 <= val <= 3650:
            return ("pro7" if val == 7 else "pro_days"), val
    m_wk = re.fullmatch(r"(\d{1,3})(?:н|нед|недели|недель|w)", s)
    if m_wk:
        val = int(m_wk.group(1)) * 7
        return ("pro7" if val == 7 else "pro_days"), val
    m_mo = re.fullmatch(r"(\d{1,2})(?:мес|месяц|месяца|месяцев|mo)", s)
    if m_mo:
        val = int(m_mo.group(1)) * 30
        return "pro_days", val
    return None, 0


def _build_promos_list_text():
    rows = list_promocodes_db(limit=25)
    if not rows:
        return (
            "🎁 Промокодов пока нет.\n"
            "Создать: <code>. создать промокод 15% ADONIS 50 24ч</code>\n"
            "Или на время PRO: <code>. создать промокод 12ч VIP12 20 24ч</code>"
        )
    now = int(time.time())
    lines = []
    for code, ptype, val, max_u, used_c, exp_at, is_act, extra_data in rows:
        expired = bool(exp_at > 0 and now >= exp_at)
        exhausted = bool(max_u > 0 and used_c >= max_u)
        icon = "✅" if (is_act and not expired and not exhausted) else "⛔"
        lim_str = f"{used_c}/{max_u}" if max_u > 0 else f"{used_c}/∞"
        time_str = format_time_left(exp_at)
        lines.append(
            f"{icon} <code>{html.escape(code)}</code> — {format_promo_reward(ptype, val, extra_data)} "
            f"| {lim_str} | {time_str}"
        )
    return "<b>🎁 Промокоды</b>\n\n<blockquote>" + "\n".join(lines) + "</blockquote>"


@bot.message_handler(
    func=lambda m: bool(
        m.text
        and m.text.lstrip().startswith(".")
        and is_staff(m.from_user.id)
        and not is_awaiting_broadcast(m.from_user.id)
        and not is_awaiting_model(m.from_user.id)
        and not is_awaiting_promo(m.from_user.id)
    ),
    content_types=["text"],
)
def handle_admin_dot_commands(message):
    user_id = message.from_user.id
    owner = is_admin(user_id)
    body = re.sub(r"\s+", " ", message.text.lstrip()[1:].strip())
    low = body.lower()

    if low in ("админ", "admin", "помощь", "help", "модер"):
        bot.reply_to(message, get_admin_help_text() if owner else get_mod_help_text(), parse_mode="HTML")
        return

    if low in ("панель", "panel"):
        text, markup = build_staff_panel_view(user_id)
        bot.reply_to(message, text, parse_mode="HTML", reply_markup=markup)
        return

    if low in ("бэкап", "бекап", "бэкап бд", "бекап бд", "backup"):
        if not owner:
            bot.reply_to(message, "⛔ Команда доступна только владельцу.")
            return
        clear_pending_modes(user_id)
        status_msg = send_status_safe(message, "💾 Создаю резервную копию БД...")
        ok, _ = send_db_backup_to_chat(message.chat.id, caption_prefix="💾 Ручной бэкап БД")
        delete_status_safe(message.chat.id, status_msg)
        if not ok:
            bot.reply_to(message, "❌ Не удалось создать или отправить бэкап БД.")
        return

    if low in ("восстановить", "восстановить бд", "restore"):
        if not owner:
            bot.reply_to(message, "⛔ Команда доступна только владельцу.")
            return
        _start_admin_restore_mode(message)
        return

    # --- Управление тарифами (только владелец) ---
    if low in ("тарифы", "plans"):
        if not owner:
            bot.reply_to(message, "⛔ Управление тарифами доступно только владельцу.")
            return
        text, markup = build_plans_admin_view()
        bot.reply_to(message, text, parse_mode="HTML", reply_markup=markup)
        return

    if low in ("сбросить тарифы", "reset plans"):
        if not owner:
            bot.reply_to(message, "⛔ Доступно только владельцу.")
            return
        reset_plans_to_default_db()
        text, markup = build_plans_admin_view()
        bot.reply_to(message, f"✅ Тарифы сброшены на стандартные.\n\n{text}", parse_mode="HTML", reply_markup=markup)
        return

    m_add_plan = re.match(r"^(?:добавить|создать)\s+тариф\s+(.+)$", body, flags=re.IGNORECASE)
    if m_add_plan:
        if not owner:
            bot.reply_to(message, "⛔ Доступно только владельцу.")
            return
        parts = m_add_plan.group(1).strip().split()
        if len(parts) < 5:
            bot.reply_to(
                message,
                "⚠️ Формат: <code>. добавить тариф id тип зв руб Название [лимит/д]</code>\n"
                "Примеры:\n"
                "• <code>. добавить тариф pack30 30сканов 180 350 🚀 30 сканов</code>\n"
                "• <code>. добавить тариф pro14 14д 220 400 ⚡ PRO 14 дней 12/д</code>\n"
                "• <code>. добавить тариф pro12h 12ч 60 120 ⏱ PRO 12 часов 8/д</code>",
                parse_mode="HTML",
            )
            return

        pid_raw, type_tok, stars_tok, rub_tok = parts[0], parts[1], parts[2], parts[3]
        if not stars_tok.isdigit() or not rub_tok.isdigit():
            bot.reply_to(message, "⚠️ Цена в звёздах и рублях должна быть целым числом.")
            return
        ptype, pamount = _parse_plan_type_token(type_tok)
        if not ptype:
            bot.reply_to(
                message,
                "⚠️ Некорректный тип тарифа. Укажи: <code>5сканов</code>, <code>12ч</code>, <code>7д</code>, <code>30д</code> или <code>навсегда</code>.",
                parse_mode="HTML",
            )
            return

        title_tokens = list(parts[4:])
        daily_lim = 0
        if title_tokens:
            m_dl = re.fullmatch(r"(?:лимит=)?(\d{1,3})(?:/д|вдень|/день)?", title_tokens[-1].lower())
            if m_dl and ptype != "pack" and len(title_tokens) >= 2:
                daily_lim = int(m_dl.group(1))
                title_tokens.pop()
        title_str = " ".join(title_tokens).strip()
        if not title_str:
            bot.reply_to(message, "⚠️ Укажи название тарифа.")
            return

        try:
            saved_id = upsert_plan_db(
                pid_raw,
                title_str,
                int(stars_tok),
                int(rub_tok),
                ptype,
                amount=pamount,
                daily_limit=daily_lim,
            )
        except Exception as err:
            bot.reply_to(message, f"⚠️ Ошибка создания тарифа: {html.escape(str(err))}", parse_mode="HTML")
            return

        bot.reply_to(
            message,
            f"✅ Тариф <code>{html.escape(saved_id)}</code> (<b>{html.escape(title_str)}</b>) "
            f"сохранён: <b>{stars_tok} ⭐ / {rub_tok} ₽</b> и уже доступен в /buy!",
            parse_mode="HTML",
        )
        return

    m_price = re.match(
        r"^(?:цена|изменить\s+тариф)\s+(\S+)\s+(\d+)\s+(\d+)(?:\s+(.+))?$",
        body,
        flags=re.IGNORECASE,
    )
    if m_price:
        if not owner:
            bot.reply_to(message, "⛔ Доступно только владельцу.")
            return
        pid = m_price.group(1).strip().lower()
        new_st = int(m_price.group(2))
        new_rb = int(m_price.group(3))
        new_title = (m_price.group(4) or "").strip() or None
        if update_plan_prices_db(pid, stars=new_st, rub=new_rb, title=new_title):
            p = get_plan_any(pid)
            bot.reply_to(
                message,
                f"✅ Тариф <code>{html.escape(pid)}</code> (<b>{html.escape(p['title'])}</b>) обновлён: "
                f"<b>{p['stars']} ⭐ / {p['rub']} ₽</b>.",
                parse_mode="HTML",
            )
        else:
            bot.reply_to(message, f"⚠️ Тариф <code>{html.escape(pid)}</code> не найден. См. <code>. тарифы</code>.", parse_mode="HTML")
        return

    m_toggle_plan = re.match(r"^тариф\s+(вкл|выкл)\s+(\S+)$", body, flags=re.IGNORECASE)
    if m_toggle_plan:
        if not owner:
            bot.reply_to(message, "⛔ Доступно только владельцу.")
            return
        act = m_toggle_plan.group(1).lower() == "вкл"
        pid = m_toggle_plan.group(2).strip().lower()
        if toggle_plan_active_db(pid, act):
            bot.reply_to(
                message,
                f"{'✅ Тариф показан в /buy' if act else '🙈 Тариф скрыт из /buy'}: <code>{html.escape(pid)}</code>.",
                parse_mode="HTML",
            )
        else:
            bot.reply_to(message, f"⚠️ Тариф <code>{html.escape(pid)}</code> не найден.", parse_mode="HTML")
        return

    m_del_plan = re.match(r"^удалить\s+тариф\s+(\S+)$", body, flags=re.IGNORECASE)
    if m_del_plan:
        if not owner:
            bot.reply_to(message, "⛔ Доступно только владельцу.")
            return
        pid = m_del_plan.group(1).strip().lower()
        if delete_plan_db(pid):
            bot.reply_to(message, f"🗑 Тариф <code>{html.escape(pid)}</code> удалён.", parse_mode="HTML")
        else:
            bot.reply_to(message, f"⚠️ Тариф <code>{html.escape(pid)}</code> не найден.", parse_mode="HTML")
        return

    # --- Управление модераторами (только владелец) ---
    if low in ("модераторы", "модеры", "mods"):
        if not owner:
            bot.reply_to(message, "⛔ Управление модераторами доступно только владельцу.")
            return
        text, markup = build_mods_admin_view()
        bot.reply_to(message, text, parse_mode="HTML", reply_markup=markup)
        return

    m_add_mod = re.match(
        r"^(?:(?:добавить|назначить)\s+модератора|модер\s*\+)\s+(\S+)$",
        body,
        flags=re.IGNORECASE,
    )
    if m_add_mod:
        if not owner:
            bot.reply_to(message, "⛔ Доступно только владельцу.")
            return
        target_id = resolve_target_user(m_add_mod.group(1))
        if not target_id:
            bot.reply_to(message, "⚠️ Пользователь не найден в базе. Укажи числовой ID или попроси его написать /start.")
            return
        if is_admin(target_id):
            bot.reply_to(message, "👑 Этот пользователь уже является владельцем бота.")
            return
        add_moderator_db(target_id, added_by=user_id)
        setup_bot_commands()
        bot.reply_to(message, f"✅ Пользователь <code>{target_id}</code> назначен <b>модератором</b>.", parse_mode="HTML")
        try:
            bot.send_message(
                target_id,
                "🛡 Тебе выданы права <b>модератора</b> в Adonis PSL!\n"
                "Напиши <code>. админ</code> или открой «Панель модератора» в /start.",
                parse_mode="HTML",
            )
        except Exception:
            pass
        return

    m_del_mod = re.match(
        r"^(?:(?:снять|удалить)\s+модератора|модер\s*\-)\s+(\S+)$",
        body,
        flags=re.IGNORECASE,
    )
    if m_del_mod:
        if not owner:
            bot.reply_to(message, "⛔ Доступно только владельцу.")
            return
        target_id = resolve_target_user(m_del_mod.group(1))
        if not target_id:
            bot.reply_to(message, "⚠️ Пользователь не найден в базе.")
            return
        if remove_moderator_db(target_id):
            setup_bot_commands()
            bot.reply_to(message, f"❌ Права модератора сняты с <code>{target_id}</code>.", parse_mode="HTML")
        else:
            bot.reply_to(message, f"ℹ️ <code>{target_id}</code> не является модератором.", parse_mode="HTML")
        return

    if low in ("стата", "статистика", "stats"):
        bot.reply_to(message, get_bot_stats_text(), parse_mode="HTML")
        return
# ... existing code ...
    m_give_all = re.match(
        r"^выдать\s+всем(?:\s+(?:сканы|сканов|рейты|рейтов))?\s+(\d+)$",
        body,
        flags=re.IGNORECASE,
    )
    if m_give_all:
        if not owner:
            bot.reply_to(message, "⛔ Массовые операции доступны только владельцу.")
            return
        amount = int(m_give_all.group(1))
# ... existing code ...
    m_take_all = re.match(
        r"^(?:забрать\s+у\s+всех|списать\s+у\s+всех)(?:\s+(?:сканы|сканов|рейты|рейтов))?\s+(\S+)$",
        body,
        flags=re.IGNORECASE,
    )
    if m_take_all:
        if not owner:
            bot.reply_to(message, "⛔ Массовые операции доступны только владельцу.")
            return
        arg = m_take_all.group(1).lower()
# ... existing code ...
    if low in ("забрать стартовый", "снять стартовый"):
        if not owner:
            bot.reply_to(message, "⛔ Массовые операции доступны только владельцу.")
            return
        with db_conn() as conn:
# ... existing code ...
    if low in ("очистить кэш", "кэш", "clear_cache"):
        if not owner:
            bot.reply_to(message, "⛔ Очистка кэша доступна только владельцу.")
            return
        with db_conn() as conn:
            conn.cursor().execute("DELETE FROM photo_cache")
        bot.reply_to(message, "✅ Кэш фото очищен.")
        return

    if low in ("промокоды", "промо", "promos"):
        bot.reply_to(message, _build_promos_list_text(), parse_mode="HTML")
        return

    m_del_promo = re.match(r"^(?:удалить|отключить)\s+промокод\s+(\S+)$", body, flags=re.IGNORECASE)
    if m_del_promo:
        if not owner:
            bot.reply_to(message, "⛔ Управление промокодами доступно только владельцу.")
            return
        code = m_del_promo.group(1).strip().upper()
        if deactivate_promocode_db(code):
            bot.reply_to(message, f"🗑 Промокод <code>{html.escape(code)}</code> отключён.", parse_mode="HTML")
        else:
            bot.reply_to(message, f"⚠️ Промокод <code>{html.escape(code)}</code> не найден.", parse_mode="HTML")
        return

    m_give_promo = re.match(r"^выдать\s+промокод\s+(\S+)\s+(\S+)$", body, flags=re.IGNORECASE)
    if m_give_promo:
        if not owner:
            bot.reply_to(message, "⛔ Доступно только владельцу.")
            return
        target_id = resolve_target_user(m_give_promo.group(1))
        code = m_give_promo.group(2).strip().upper()
        if not target_id:
            bot.reply_to(message, "⚠️ Пользователь не найден в базе.")
            return
        ok, _, res_msg = activate_promocode_for_user(target_id, code)
        if not ok:
            bot.reply_to(message, f"⚠️ Не удалось активировать: {res_msg}", parse_mode="HTML")
            return
        bot.reply_to(message, f"✅ Промокод <code>{html.escape(code)}</code> активирован юзеру <code>{target_id}</code>.", parse_mode="HTML")
        try:
            bot.send_message(target_id, res_msg, parse_mode="HTML")
        except Exception:
            pass
        return

    m_new_promo = re.match(r"^создать\s+промокод\s+(.+)$", body, flags=re.IGNORECASE)
    if m_new_promo:
        if not owner:
            bot.reply_to(message, "⛔ Создание промокодов доступно только владельцу.")
            return
        tokens = m_new_promo.group(1).strip().split()
        if len(tokens) < 2:
            bot.reply_to(
                message,
                "⚠️ Формат: <code>. создать промокод НАГРАДА КОД [лимит] [срок]</code>\n"
                "Примеры:\n"
                "• <code>. создать промокод 15% ADONIS 50 24ч</code> (скидка)\n"
                "• <code>. создать промокод 3скана START 100 7д</code> (сканы)\n"
                "• <code>. создать промокод 2ч TRYPRO 30 24ч</code> (PRO на 2 часа)\n"
                "• <code>. создать промокод 7д WEEKPRO 10</code> (PRO на 7 дней)\n"
                "• <code>. создать промокод навсегда KING 1</code> (PRO Навсегда)\n"
                "• <code>. создать промокод тариф:pro7 GIFT7 5</code> (любой тариф)",
                parse_mode="HTML",
            )
            return

        ptype, pval, extra_data = parse_promo_reward_token(tokens[0])
        if not ptype:
            bot.reply_to(
                message,
                "⚠️ Некорректная награда.\n"
                "Доступно: <code>15%</code>, <code>5сканов</code>, <code>30м</code>, <code>2ч</code>, "
                "<code>3д</code>, <code>1нед</code>, <code>2мес</code>, <code>навсегда</code>, <code>тариф:pro7</code>.",
                parse_mode="HTML",
            )
            return

        code = tokens[1].strip().upper()
        if not re.fullmatch(r"[A-Z0-9_\-]{2,24}", code):
            bot.reply_to(
                message,
                "⚠️ Код должен быть длиной 2–24 символа (только латиница, цифры, _ или -).",
                parse_mode="HTML",
            )
            return

        max_uses = 0
        duration_sec = 0
        for extra in tokens[2:]:
            if extra.isdigit():
                max_uses = int(extra)
                continue
            parsed_dur = parse_promo_duration_token(extra)
            if parsed_dur is not None:
                duration_sec = parsed_dur
                continue
            bot.reply_to(
                message,
                f"⚠️ Не понял параметр <code>{html.escape(extra)}</code>.\n"
                "Лимит — число (например <code>50</code>), срок — <code>30м</code>, <code>24ч</code>, <code>7д</code> или <code>1мес</code>.",
                parse_mode="HTML",
            )
            return

        expires_at = create_promocode_db(
            code, ptype, pval, max_uses=max_uses, duration_sec=duration_sec, extra_data=extra_data
        )
        uname = get_bot_username()
        link_line = (
            f"\nСсылка автоактивации:\n<code>https://t.me/{uname}?start=promo_{code}</code>"
            if uname
            else ""
        )
        lim_txt = f"{max_uses} активаций" if max_uses > 0 else "безлимит"
        exp_txt = f"до {format_datetime_from_ts(expires_at)} ({format_time_left(expires_at)})" if expires_at > 0 else "бессрочно"
        bot.reply_to(
            message,
            f"✅ <b>Промокод создан!</b>\n\n"
            f"<blockquote>Код: <code>{html.escape(code)}</code>\n"
            f"Награда: <b>{format_promo_reward(ptype, pval, extra_data)}</b>\n"
            f"Лимит: <b>{lim_txt}</b>\n"
            f"Срок жизни: <b>{exp_txt}</b></blockquote>"
            f"{link_line}",
            parse_mode="HTML",
        )
        return

    m_model = re.match(r"^(?:модель|модели|model|models)(?:\s+(.+))?$", body, flags=re.IGNORECASE)
    if m_model:
        if not owner:
            bot.reply_to(message, "⛔ Смена модели доступна только владельцу.")
            return
        clear_pending_modes(user_id)
# ... existing code ...
    if low == "рассылка":
        if not owner:
            bot.reply_to(message, "⛔ Рассылка доступна только владельцу.")
            return
        clear_pending_modes(user_id)
# ... existing code ...
    m_grant = re.match(r"^выдать\s+премиум\s+(\S+)(?:\s+(\S+))?$", body, flags=re.IGNORECASE)
    if m_grant:
        target_id = resolve_target_user(m_grant.group(1))
        if not target_id:
            bot.reply_to(message, "⚠️ Пользователь не найден в базе. Укажи ID или дождись, пока он напишет боту.")
            return
        dur_raw = (m_grant.group(2) or "навсегда").lower()
        ensure_user(target_id)

        if dur_raw in ("навсегда", "0", "life", "forever"):
            if not owner:
                bot.reply_to(message, "⛔ Выдавать PRO Навсегда может только владелец.")
                return
            with db_conn() as conn:
                conn.cursor().execute(
                    "UPDATE users SET is_premium = 1, pro_tier = 2, pro_until = 0, pro_source = 'admin', pro_daily_limit = 0 WHERE user_id = ?",
                    (target_id,),
                )
            bot.reply_to(message, f"✅ Выдан <b>PRO Навсегда</b> для <code>{target_id}</code>.", parse_mode="HTML")
            try:
                bot.send_message(target_id, "💎 Тебе активирован <b>PRO Навсегда</b>!", parse_mode="HTML")
            except Exception:
                pass
            return

        if dur_raw.isdigit() and int(dur_raw) > 0:
            dur_sec = int(dur_raw) * 86400
        else:
            dur_sec = parse_promo_duration_token(dur_raw)

        if not dur_sec:
            bot.reply_to(
                message,
                "⚠️ Укажи срок (<code>30м</code>, <code>12ч</code>, <code>7</code>, <code>30д</code>) или <code>навсегда</code>.",
                parse_mode="HTML",
            )
            return

        if not owner and dur_sec > 30 * 86400:
            bot.reply_to(message, "⛔ Модератор может выдавать PRO не более чем на 30 дней.")
            return

        target_tier = 3 if dur_sec == PRO7_DAYS * 86400 else 1
        ok_gr, until_ts = grant_pro_seconds_to_user(target_id, dur_sec, source="admin", tier=target_tier)
        if not ok_gr:
            bot.reply_to(
                message,
                f"ℹ️ У <code>{target_id}</code> уже активен <b>PRO Навсегда</b>. "
                "Чтобы снять его, используй <code>. забрать премиум</code>.",
                parse_mode="HTML",
            )
            return

        dur_label = format_duration_human(dur_sec)
        until_fmt = format_datetime_from_ts(until_ts)
        bot.reply_to(
            message,
            f"✅ Выдан <b>PRO на {dur_label}</b> (до {until_fmt}) для <code>{target_id}</code>.",
            parse_mode="HTML",
        )
        try:
            bot.send_message(
                target_id,
                f"👑 Тебе активирован <b>PRO на {dur_label}</b> (до {until_fmt})!",
                parse_mode="HTML",
            )
        except Exception:
            pass
        return

    m_rev = re.match(r"^забрать\s+премиум\s+(\S+)$", body, flags=re.IGNORECASE)
    if m_rev:
        target_id = resolve_target_user(m_rev.group(1))
        if not target_id:
            bot.reply_to(message, "⚠️ Пользователь не найден в базе.")
            return
        if not owner and is_staff(target_id):
            bot.reply_to(message, "⛔ Нельзя снимать PRO у администрации.")
            return
        ensure_user(target_id)
        with db_conn() as conn:
            conn.cursor().execute(
                "UPDATE users SET is_premium = 0, pro_tier = 0, pro_until = 0, pro_source = '', pro_daily_limit = 0 WHERE user_id = ?",
                (target_id,),
            )
        bot.reply_to(message, f"❌ PRO снят у <code>{target_id}</code>.", parse_mode="HTML")
        return
# ... existing code ...
    m_ban = re.match(r"^(бан|разбан)\s+(\S+)$", body, flags=re.IGNORECASE)
    if m_ban:
        action = m_ban.group(1).lower()
        target_id = resolve_target_user(m_ban.group(2))
        if not target_id:
            bot.reply_to(message, "⚠️ Пользователь не найден в базе.")
            return
        if is_admin(target_id) or (not owner and is_moderator(target_id)):
            bot.reply_to(message, "⚠️ Нельзя забанить администратора или модератора.")
            return
# ... existing code ...
def _format_full_breakdown(full_text, geom=None):
    parts = []
    if geom and geom.get("metrics"):
        pts_cnt = geom.get("points_count") or 500
        title = (
            f"📐 Пропорции ({pts_cnt} точек, полный охват лица):"
            if geom.get("source") == "mediapipe"
            else "📐 Пропорции лица:"
        )
        lines = [title]
        for m in geom["metrics"]:
            if m.get("display"):
                lines.append(f"• {m['name']}: {m['display']} — {m['status']} ({m['norm']})")
            else:
                lines.append(f"• {m['name']}: {m['status']} ({m['norm']})")
        lines.append(f"• Симметрия (18 пар, 3D): {geom['symmetry_pct']:.1f}% — {geom['symmetry_status']}")
        sz = geom.get("symmetry_zones") or {}
        if sz:
            lines.append(
                f"  По зонам: глаза {sz.get('eyes', 0):.0f}% | брови {sz.get('brows', 0):.0f}% | "
                f"нос/рот {sz.get('midface', 0):.0f}% | контур {sz.get('contour', 0):.0f}%"
            )
        if geom.get("face_shape"):
            lines.append(f"• Форма лица: {geom['face_shape']}")
        scv = geom.get("skin_cv")
        if scv:
            lines.append(
                f"• CV-контроль кожи ({int(scv['confidence'] * 100)}%): {scv['lighting_note']}"
            )
        parts.append("\n".join(lines))
    if full_text:
        parts.append(full_text.strip())
    return "\n\n".join(parts)
# ... existing code ...
def _has_enough_scans_for_battle(user_id):
    if is_admin(user_id):
        return True, 0, 0
    free_limit, pro_tier, _, _ = get_user_access(user_id)
    if pro_tier > 0:
        daily_limit = get_user_pro_daily_limit(user_id, pro_tier)
        rem_today = get_pro_remaining_today(user_id, pro_tier)
        return (rem_today + free_limit) >= BATTLE_SCAN_COST, pro_tier, daily_limit
    return free_limit >= BATTLE_SCAN_COST, 0, 0
# ... existing code ...
    admin_user = is_admin(user_id)
    free_limit, pro_tier, _, _ = get_user_access(user_id)
    daily_limit = get_user_pro_daily_limit(user_id, pro_tier)
# ... existing code ...
    free_limit, pro_tier, _, _ = get_user_access(user_id)
    admin_user = is_admin(user_id)
    daily_limit = get_user_pro_daily_limit(user_id, pro_tier)
# ... existing code ...
    free_limit, pro_tier, _, _ = get_user_access(user_id)
    admin_user = is_admin(user_id)
    daily_limit = get_user_pro_daily_limit(user_id, pro_tier)
# ... existing code ...
        if is_admin(user_id) or pro_tier == 2:
            priority = 0
            status_text = "⚔️ Баттл 1 на 1: сравниваю обоих бойцов (топ-приоритет)..."
        elif is_moderator(user_id) or pro_tier == 1:
            priority = 1
            status_text = "⚔️ Баттл 1 на 1: сравниваю обоих бойцов (PRO-приоритет)..."
# ... existing code ...
        if is_admin(user_id) or pro_tier == 2:
            priority = 0
            status_text = (
                "📐 Анализирую боковой профиль (топ-приоритет)..."
                if is_profile_mode
                else f"⚡ {front_label} (топ-приоритет)..."
            )
        elif is_moderator(user_id) or pro_tier == 1:
            priority = 1
            status_text = (
                "📐 Анализирую боковой профиль (PRO-приоритет)..."
                if is_profile_mode
                else f"⚡ {front_label} (PRO-приоритет)..."
            )
# ... existing code ...
def check_plan_allowed(user_id, plan):
    if plan["type"] in ("pro7", "pro30", "pro_days", "pro_hours", "pro_life"):
        _, pro_tier, _, _ = get_user_access(user_id)
        if pro_tier == 2:
            return False, "У тебя уже активен PRO Навсегда!"
    return True, None


@bot.pre_checkout_query_handler(func=lambda query: True)
def handle_pre_checkout(pre_checkout_query):
    user_id = pre_checkout_query.from_user.id
    if is_user_banned(user_id):
        bot.answer_pre_checkout_query(pre_checkout_query.id, ok=False, error_message="Доступ ограничен.")
        return

    payload = pre_checkout_query.invoice_payload or ""
    parts = payload.split(":")
    plan = get_plan_any(parts[1]) if len(parts) in (3, 4) else None
    if len(parts) in (3, 4) and parts[0] == "plan" and plan and parts[1] in PLANS and parts[2] == str(user_id):
        plan_id = parts[1]
        promo_code = parts[3].strip().upper() if len(parts) == 4 else ""
# ... existing code ...
@bot.message_handler(content_types=["successful_payment"])
def handle_successful_payment(message):
    sp = message.successful_payment
    user_id = message.from_user.id
    parts = (sp.invoice_payload or "").split(":")
    plan = get_plan_any(parts[1]) if len(parts) in (3, 4) else None
    if len(parts) not in (3, 4) or parts[0] != "plan" or not plan or parts[2] != str(user_id):
        log_error(f"Некорректный successful_payment payload от {user_id}: {sp.invoice_payload}")
        return

    plan_id = parts[1]
    promo_code = parts[3].strip().upper() if len(parts) == 4 else ""
# ... existing code ...
        if api_status == "paid":
            ok_fulfill, plan_title = fulfill_crypto_payment(inv_id, item, notify_user=False)
            safe_answer(call.id, "Оплата подтверждена!", show_alert=True)
            title_txt = plan_title or (get_plan_any(plan_id) or {}).get("title", "Тариф")
            text, markup = build_main_menu_view(user_id)
# ... existing code ...
    elif data == "model_reset_cd":
        if not is_admin(user_id):
            safe_answer(call.id, "Нет прав.", show_alert=True)
            return
        reset_model_cooldowns()
        safe_answer(call.id, "Паузы 404/429 сброшены!", show_alert=True)

    elif data == "staff_panel":
        if not is_staff(user_id):
            safe_answer(call.id, "Нет прав.", show_alert=True)
            return
        clear_pending_modes(user_id)
        safe_answer(call.id)
        text, markup = build_staff_panel_view(user_id)
        edit_or_send(chat_id, text, reply_markup=markup, message_id=edit_id)

    elif data == "staff_stats":
        if not is_staff(user_id):
            safe_answer(call.id, "Нет прав.", show_alert=True)
            return
        safe_answer(call.id)
        markup = InlineKeyboardMarkup(row_width=2)
        markup.add(
            InlineKeyboardButton("🔄 Обновить", callback_data="staff_stats"),
            InlineKeyboardButton("⬅️ В панель", callback_data="staff_panel"),
        )
        edit_or_send(chat_id, get_bot_stats_text(), reply_markup=markup, message_id=edit_id)

    elif data == "staff_pro":
        if not is_staff(user_id):
            safe_answer(call.id, "Нет прав.", show_alert=True)
            return
        safe_answer(call.id)
        markup = InlineKeyboardMarkup(row_width=2)
        markup.add(
            InlineKeyboardButton("💳 Купленные", callback_data="staff_pro_paid"),
            InlineKeyboardButton("🤝 За друзей", callback_data="staff_pro_ref"),
        )
        markup.add(
            InlineKeyboardButton("🎁 Промо", callback_data="staff_pro_promo"),
            InlineKeyboardButton("⬅️ В панель", callback_data="staff_panel"),
        )
        edit_or_send(chat_id, build_pro_list_text(""), reply_markup=markup, message_id=edit_id)

    elif data in ("staff_pro_paid", "staff_pro_ref", "staff_pro_promo"):
        if not is_staff(user_id):
            safe_answer(call.id, "Нет прав.", show_alert=True)
            return
        safe_answer(call.id)
        flt = {"staff_pro_paid": "купленные", "staff_pro_ref": "друзья", "staff_pro_promo": "промо"}[data]
        markup = InlineKeyboardMarkup(row_width=2)
        markup.add(
            InlineKeyboardButton("👑 Все PRO", callback_data="staff_pro"),
            InlineKeyboardButton("⬅️ В панель", callback_data="staff_panel"),
        )
        edit_or_send(chat_id, build_pro_list_text(flt), reply_markup=markup, message_id=edit_id)

    elif data == "staff_plans":
        if not is_admin(user_id):
            safe_answer(call.id, "Только для владельца.", show_alert=True)
            return
        safe_answer(call.id)
        text, markup = build_plans_admin_view()
        edit_or_send(chat_id, text, reply_markup=markup, message_id=edit_id)

    elif data == "staff_mods":
        if not is_admin(user_id):
            safe_answer(call.id, "Только для владельца.", show_alert=True)
            return
        safe_answer(call.id)
        text, markup = build_mods_admin_view()
        edit_or_send(chat_id, text, reply_markup=markup, message_id=edit_id)

    elif data == "staff_promos":
        if not is_staff(user_id):
            safe_answer(call.id, "Нет прав.", show_alert=True)
            return
        safe_answer(call.id)
        markup = InlineKeyboardMarkup(row_width=2)
        markup.add(
            InlineKeyboardButton("🔄 Обновить", callback_data="staff_promos"),
            InlineKeyboardButton("⬅️ В панель", callback_data="staff_panel"),
        )
        edit_or_send(chat_id, _build_promos_list_text(), reply_markup=markup, message_id=edit_id)

    elif data == "staff_help":
        if not is_staff(user_id):
            safe_answer(call.id, "Нет прав.", show_alert=True)
            return
        safe_answer(call.id)
        markup = InlineKeyboardMarkup()
        markup.add(InlineKeyboardButton("⬅️ В панель", callback_data="staff_panel"))
        help_txt = get_admin_help_text() if is_admin(user_id) else get_mod_help_text()
        edit_or_send(chat_id, help_txt, reply_markup=markup, message_id=edit_id)

    elif data == "staff_models":
        if not is_admin(user_id):
            safe_answer(call.id, "Только для владельца.", show_alert=True)
            return
        safe_answer(call.id)
        text, markup = build_model_manager_view()
        edit_or_send(chat_id, text, reply_markup=markup, message_id=edit_id)

    elif data == "staff_backup":
        if not is_admin(user_id):
            safe_answer(call.id, "Только для владельца.", show_alert=True)
            return
        safe_answer(call.id, "Создаю бэкап...")
        ok, _ = send_db_backup_to_chat(chat_id, caption_prefix="💾 Ручной бэкап БД")
        if not ok:
            bot.send_message(chat_id, "❌ Не удалось отправить бэкап БД.")

    elif data == "staff_broadcast":
        if not is_admin(user_id):
            safe_answer(call.id, "Только для владельца.", show_alert=True)
            return
        clear_pending_modes(user_id)
        with _broadcast_lock:
            _broadcast_state[user_id] = {"step": "await_content"}
        safe_answer(call.id, "Отправь пост для рассылки")
        markup = InlineKeyboardMarkup()
        markup.add(InlineKeyboardButton("❌ Отмена", callback_data="bc_cancel"))
        edit_or_send(
            chat_id,
            "📢 <b>Режим рассылки</b>\n\n"
            "Отправь следующим сообщением <b>текст</b> или <b>фото с подписью</b>. "
            "Перед отправкой покажу предпросмотр.",
            reply_markup=markup,
            message_id=edit_id,
        )

    elif data == "bc_cancel":
# ... existing code ...
if __name__ == "__main__":
    init_db()
    ensure_user_columns()
    load_active_models_from_db()
    load_plans_from_db()
    load_moderators_from_db()
    setup_bot_commands()
    start_scan_workers()
    start_auto_backup_worker()
    crypto_poller.start()
    is_mediapipe_available()
    uname = get_bot_username()
    cb_info = "CryptoBot ON" if crypto_client.is_enabled() else "CryptoBot OFF"
    print(f"🚀 Adonis PSL Bot (@{uname or 'unknown'}) запущен! [{cb_info}] [DB: {DB_PATH}] [Plans: {len(PLANS)}]")
# ... existing code ...