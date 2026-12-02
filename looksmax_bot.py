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

        with _plans_lock:
            paid_sources = {"pro7", "pro30", "pro180"} | set(PLANS.keys())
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

        eff_cur_dl = cur_dl if cur_dl > 0 else get_pro_daily_limit_for_tier(cur_tier)
        eff_new_dl = dl if dl > 0 else get_pro_daily_limit_for_tier(tier)
        if is_active_timed and eff_cur_dl > eff_new_dl:
            final_tier = cur_tier
            final_dl = cur_dl
        else:
            final_tier = tier
            final_dl = dl

        with _plans_lock:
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
_gemini_local = threading.local()
_font_cache = {}
_font_lock = threading.Lock()
_mp_lock = threading.Lock()
_mp_landmarker = None
_mp_legacy_mesh = None
_mp_init_tried = False
_mp_mode = None  # "tasks" | "legacy" | None


def _get_gemini_session():
    sess = getattr(_gemini_local, "session", None)
    if sess is None:
        sess = requests.Session()
        _gemini_local.session = sess
    return sess


def download_telegram_image_bytes(file_id, max_size=MAX_IMAGE_FILE_SIZE):
    file_info = bot.get_file(file_id)
    if getattr(file_info, "file_size", 0) and file_info.file_size > max_size:
        raise ValueError("Файл слишком большой (максимум 15 МБ).")
    raw = bot.download_file(file_info.file_path)
    if not raw:
        raise ValueError("Не удалось скачать изображение из Telegram.")
    if len(raw) > max_size:
        raise ValueError("Файл слишком большой (максимум 15 МБ).")
    return raw


def preprocess_image_bytes(raw_bytes, max_side=1280):
    with io.BytesIO(raw_bytes) as bio, Image.open(bio) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        if w < 64 or h < 64:
            raise ValueError("Изображение слишком маленькое. Пришли чёткое фото лица.")
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            nw = max(64, int(round(w * scale)))
            nh = max(64, int(round(h * scale)))
            img = img.resize((nw, nh), Image.Resampling.LANCZOS)
            w, h = nw, nh
        with io.BytesIO() as out:
            img.save(out, format="JPEG", quality=92, optimize=True)
            return out.getvalue(), (w, h)


def _ensure_landmarker_model_file():
    if os.path.isfile(FACE_LANDMARKER_MODEL_PATH) and os.path.getsize(FACE_LANDMARKER_MODEL_PATH) > 500_000:
        return True
    try:
        os.makedirs(os.path.dirname(os.path.abspath(FACE_LANDMARKER_MODEL_PATH)), exist_ok=True)
        tmp_path = FACE_LANDMARKER_MODEL_PATH + ".part"
        resp = requests.get(FACE_LANDMARKER_MODEL_URL, timeout=(10, 60), stream=True)
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=131072):
                if chunk:
                    f.write(chunk)
        if os.path.getsize(tmp_path) > 500_000:
            os.replace(tmp_path, FACE_LANDMARKER_MODEL_PATH)
            print(f"[MediaPipe] Модель скачана: {FACE_LANDMARKER_MODEL_PATH}")
            return True
    except Exception as e:
        log_error(f"Не удалось скачать face_landmarker.task: {e}")
    return False


def _init_mediapipe_once():
    global _mp_landmarker, _mp_legacy_mesh, _mp_init_tried, _mp_mode
    with _mp_lock:
        if _mp_init_tried:
            return _mp_mode is not None
        _mp_init_tried = True
        if mp is None or np is None:
            _mp_mode = None
            return False

        # Попытка 1: современный Tasks API (FaceLandmarker, 478 точек)
        try:
            if hasattr(mp, "tasks") and _ensure_landmarker_model_file():
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                base_opts = mp_python.BaseOptions(model_asset_path=FACE_LANDMARKER_MODEL_PATH)
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=base_opts,
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.45,
                    min_face_presence_confidence=0.45,
                    output_face_blendshapes=False,
                    output_facial_transformation_matrixes=False,
                )
                _mp_landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
                _mp_mode = "tasks"
                print("[MediaPipe] FaceLandmarker (Tasks API) активен.")
                return True
        except Exception as e:
            log_error(f"MediaPipe Tasks API недоступен: {e}")

        # Попытка 2: legacy FaceMesh
        try:
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                _mp_legacy_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.45,
                )
                _mp_mode = "legacy"
                print("[MediaPipe] FaceMesh (Legacy API) активен.")
                return True
        except Exception as e:
            log_error(f"MediaPipe Legacy API недоступен: {e}")

        _mp_mode = None
        return False


def is_mediapipe_available():
    return _init_mediapipe_once()


def _detect_raw_landmarks(rgb_np):
    if not _init_mediapipe_once():
        return None
    with _mp_lock:
        try:
            if _mp_mode == "tasks" and _mp_landmarker is not None:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_np)
                res = _mp_landmarker.detect(mp_img)
                if not res or not res.face_landmarks:
                    return None
                return res.face_landmarks[0]
            if _mp_mode == "legacy" and _mp_legacy_mesh is not None:
                res = _mp_legacy_mesh.process(rgb_np)
                if not res or not res.multi_face_landmarks:
                    return None
                return res.multi_face_landmarks[0].landmark
        except Exception as e:
            log_error(f"Ошибка распознавания MediaPipe: {e}")
            return None
    return None


def _estimate_head_pose(pts_px):
    """Оценивает углы поворота головы (yaw, pitch, roll в градусах) по 3D-точкам."""
    le = pts_px[33]
    re = pts_px[263]
    nose = pts_px[1]
    forehead = pts_px[10]
    chin = pts_px[152]

    dx_eye = float(re[0] - le[0])
    dy_eye = float(re[1] - le[1])
    dz_eye = float(re[2] - le[2])
    eye_dist = max(1e-5, math.hypot(dx_eye, dy_eye))

    roll = math.degrees(math.atan2(dy_eye, max(1e-5, dx_eye)))
    yaw_z = math.degrees(math.atan2(dz_eye, eye_dist))
    eye_mid_x = 0.5 * (le[0] + re[0])
    yaw_x = ((nose[0] - eye_mid_x) / eye_dist) * 48.0
    yaw = 0.55 * yaw_z + 0.45 * yaw_x

    face_dy = float(chin[1] - forehead[1])
    face_dz = float(chin[2] - forehead[2])
    pitch = math.degrees(math.atan2(face_dz, max(1e-5, face_dy)))

    return {
        "yaw": max(-45.0, min(45.0, float(yaw))),
        "pitch": max(-35.0, min(35.0, float(pitch))),
        "roll": max(-35.0, min(35.0, float(roll))),
    }


def _align_points_3d(pts_px, pose):
    """Выравнивает 3D-облако точек лица, компенсируя roll, yaw и pitch."""
    center = pts_px[168].copy()
    shifted = pts_px - center

    r_rad = -math.radians(pose["roll"])
    y_rad = -math.radians(pose["yaw"] * 0.72)
    p_rad = -math.radians(pose["pitch"] * 0.65)

    cr, sr = math.cos(r_rad), math.sin(r_rad)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    cy, sy = math.cos(y_rad), math.sin(y_rad)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)

    cp, sp = math.cos(p_rad), math.sin(p_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)

    rot = rx @ ry @ rz
    aligned = shifted @ rot.T + center
    return aligned


def _build_500_mesh_points(pts_norm):
    """Дополняет 478 точек MediaPipe 22 синтетическими точками лба, линии роста волос и скул -> 500 точек."""
    base_list = [(float(p[0]), float(p[1])) for p in pts_norm]
    if len(base_list) < 468:
        return base_list

    # Вектор вверх по вертикальной оси лица (от переносицы 168 к верхней точке 10)
    p10 = np.array(base_list[10], dtype=np.float64)
    p168 = np.array(base_list[168], dtype=np.float64)
    p152 = np.array(base_list[152], dtype=np.float64)
    up_vec = p10 - p168
    face_h = float(np.linalg.norm(p152 - p10))
    up_norm = float(np.linalg.norm(up_vec))
    if up_norm < 1e-5:
        up_dir = np.array([0.0, -1.0])
    else:
        up_dir = up_vec / up_norm

    # Верхняя дуга лба (линия роста волос) по 11 ключевым точкам верхней границы лица
    top_ring = [54, 103, 67, 109, 10, 338, 297, 332, 284]
    hair_shift = face_h * 0.145
    extra = []
    for idx in top_ring:
        pt = np.array(base_list[idx], dtype=np.float64)
        # Центр дуги чуть выше краёв
        center_w = 1.0 - min(0.55, abs(pt[0] - p10[0]) / max(1e-5, face_h * 0.45))
        hp = pt + up_dir * (hair_shift * (0.62 + 0.38 * center_w))
        extra.append((float(max(0.01, min(0.99, hp[0]))), float(max(0.01, min(0.99, hp[1])))))

    # Срединный пояс лба (9 точек между бровями и верхней дугой)
    brow_ref = [70, 63, 105, 66, 9, 296, 334, 293, 300]
    for b_idx, t_idx in zip(brow_ref, top_ring):
        bp = np.array(base_list[b_idx], dtype=np.float64)
        tp = np.array(base_list[t_idx], dtype=np.float64)
        mp_pt = bp * 0.48 + tp * 0.52
        extra.append((float(mp_pt[0]), float(mp_pt[1])))

    # 4 опорные скуло-гониальные точки (левая/правая скуловая дуга и угол челюсти)
    for a_idx, b_idx in ((234, 116), (454, 345), (172, 136), (397, 365)):
        pa = np.array(base_list[a_idx], dtype=np.float64)
        pb = np.array(base_list[b_idx], dtype=np.float64)
        m_pt = 0.5 * (pa + pb)
        extra.append((float(m_pt[0]), float(m_pt[1])))

    full_pts = base_list + extra
    # Добиваем или обрезаем ровно до 500
    while len(full_pts) < 500:
        full_pts.append(base_list[len(full_pts) % len(base_list)])
    return full_pts[:500]


def _compute_18pair_symmetry(aligned_pts, pose):
    """Вычисляет точную 18-парную 3D-симметрию с компенсацией поворота головы и разбивкой по 4 зонам."""
    n_pts = len(aligned_pts)
    mid_indices = [10, 168, 6, 197, 195, 5, 4, 1, 2, 164, 0, 17, 18, 200, 199, 175, 152]
    x_mid = float(np.median([aligned_pts[i][0] for i in mid_indices if i < n_pts]))

    face_w = max(1.0, float(np.linalg.norm(aligned_pts[454][:2] - aligned_pts[234][:2])))
    face_h = max(1.0, float(np.linalg.norm(aligned_pts[152][:2] - aligned_pts[10][:2])))
    yaw_abs = abs(float(pose.get("yaw", 0.0)))
    # При небольшом повороте горизонтальное проецирование чуть мягче штрафуется
    yaw_tol = 1.0 + min(0.55, yaw_abs / 32.0)

    iris_pair = (468, 473) if n_pts >= 474 else (160, 387)
    zone_pairs = {
        "eyes": [(33, 263), (133, 362), (159, 386), (145, 374), iris_pair],
        "brows": [(70, 300), (63, 293), (105, 334), (107, 336)],
        "midface": [(48, 278), (61, 291), (39, 269), (84, 314)],
        "contour": [(234, 454), (116, 345), (123, 352), (172, 397), (148, 377)],
    }
    zone_weights = {
        "eyes": 0.32,
        "brows": 0.18,
        "midface": 0.24,
        "contour": 0.26,
    }

    zone_scores = {}
    for zname, pairs in zone_pairs.items():
        errs = []
        for l_idx, r_idx in pairs:
            if l_idx >= n_pts or r_idx >= n_pts:
                continue
            pl = aligned_pts[l_idx]
            pr = aligned_pts[r_idx]
            dl_x = abs(float(pl[0]) - x_mid)
            dr_x = abs(float(pr[0]) - x_mid)
            err_x = abs(dl_x - dr_x) / (face_w * yaw_tol)
            err_y = abs(float(pl[1]) - float(pr[1])) / face_h
            # Вертикальный перекос глазом заметнее горизонтального
            pair_err = math.hypot(err_x * 1.15, err_y * 1.65)
            errs.append(pair_err)

        if not errs:
            zone_scores[zname] = 90.0
            continue
        mean_err = float(np.mean(errs))
        # Калибровка: 0.012 -> ~97%, 0.032 -> ~92%, 0.060 -> ~85%, 0.100 -> ~76%
        z_pct = 100.0 * math.exp(-mean_err * 2.55)
        zone_scores[zname] = round(max(68.0, min(98.8, z_pct)), 1)

    total_pct = sum(zone_scores[k] * zone_weights[k] for k in zone_weights)
    total_pct = round(max(68.0, min(98.5, total_pct)), 1)

    if total_pct >= 95.0:
        sym_status, sym_tone = "Идеал", "green"
    elif total_pct >= 92.0:
        sym_status, sym_tone = "Близко к идеалу", "green"
    elif total_pct >= 87.5:
        sym_status, sym_tone = "В норме", "blue"
    elif total_pct >= 83.0:
        sym_status, sym_tone = "Зона роста", "amber"
    else:
        sym_status, sym_tone = "Асимметрия", "red"

    return total_pct, sym_status, sym_tone, zone_scores


def _box_blur_2d(arr, radius):
    """Быстрое сепарабельное усреднение (box blur) на чистом numpy без OpenCV."""
    r = int(radius)
    if r <= 0 or arr.shape[0] < 3 or arr.shape[1] < 3:
        return arr.astype(np.float64, copy=True)
    k = 2 * r + 1
    padded_h = np.pad(arr.astype(np.float64), ((0, 0), (r, r)), mode="edge")
    csum_h = np.cumsum(np.pad(padded_h, ((0, 0), (1, 0)), mode="constant"), axis=1)
    blur_h = (csum_h[:, k:] - csum_h[:, :-k]) / float(k)

    padded_v = np.pad(blur_h, ((r, r), (0, 0)), mode="edge")
    csum_v = np.cumsum(np.pad(padded_v, ((1, 0), (0, 0)), mode="constant"), axis=0)
    blur_v = (csum_v[k:, :] - csum_v[:-k, :]) / float(k)
    return blur_v


def _extract_patch(rgb_arr, cx, cy, half_w, half_h):
    h, w, _ = rgb_arr.shape
    x0 = max(0, int(round(cx - half_w)))
    x1 = min(w, int(round(cx + half_w)))
    y0 = max(0, int(round(cy - half_h)))
    y1 = min(h, int(round(cy + half_h)))
    if (x1 - x0) < 10 or (y1 - y0) < 10:
        return None
    return rgb_arr[y0:y1, x0:x1].astype(np.float64)


def _remove_linear_gradient(plane):
    """Удаляет плавный линейный градиент освещения с участка кожи, чтобы тень сбоку не считалась дефектом тона."""
    ph, pw = plane.shape
    yy, xx = np.mgrid[0:ph, 0:pw]
    x_norm = (xx - pw * 0.5) / max(1.0, float(pw))
    y_norm = (yy - ph * 0.5) / max(1.0, float(ph))
    a_mat = np.column_stack([np.ones(ph * pw), x_norm.ravel(), y_norm.ravel()])
    b_vec = plane.ravel()
    try:
        coef, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
        fitted = (a_mat @ coef).reshape(ph, pw)
        return plane - fitted + float(np.mean(plane))
    except Exception:
        return plane


def analyze_skin_cv(rgb_np, pts_px):
    """Объективный CV-анализ текстуры, тона и тёмных кругов под глазами с отсечкой шума камеры и градиента света."""
    if np is None or rgb_np is None or len(pts_px) < 468:
        return None

    try:
        face_w = float(np.linalg.norm(pts_px[454][:2] - pts_px[234][:2]))
        face_h = float(np.linalg.norm(pts_px[152][:2] - pts_px[10][:2]))
        if face_w < 95.0 or face_h < 110.0:
            return None

        # 1. Патчи щёк (верхне-средняя скуловая область — чистая от бороды и глаз)
        lc_cx = float((pts_px[118][0] + pts_px[50][0] + pts_px[101][0]) / 3.0)
        lc_cy = float((pts_px[118][1] + pts_px[50][1] + pts_px[101][1]) / 3.0)
        rc_cx = float((pts_px[347][0] + pts_px[280][0] + pts_px[330][0]) / 3.0)
        rc_cy = float((pts_px[347][1] + pts_px[280][1] + pts_px[330][1]) / 3.0)
        patch_r = max(12.0, min(42.0, face_w * 0.115))

        # 2. Патч центра лба
        fh_cx = float(pts_px[151][0])
        fh_cy = float((pts_px[10][1] * 0.42 + pts_px[151][1] * 0.58))
        fh_hw = max(14.0, min(52.0, face_w * 0.16))
        fh_hh = max(10.0, min(28.0, face_h * 0.065))

        patches = []
        for cx, cy, hw, hh in (
            (lc_cx, lc_cy, patch_r, patch_r * 0.85),
            (rc_cx, rc_cy, patch_r, patch_r * 0.85),
            (fh_cx, fh_cy, fh_hw, fh_hh),
        ):
            p = _extract_patch(rgb_np, cx, cy, hw, hh)
            if p is not None:
                patches.append(p)

        if len(patches) < 2:
            return None

        # Оцениваем освещённость и перепад света между щеками
        cheek_lumas = []
        noise_estimates = []
        texture_excesses = []
        blemish_ratios = []
        tone_stds = []

        for idx_p, patch in enumerate(patches):
            r_ch = patch[:, :, 0]
            g_ch = patch[:, :, 1]
            b_ch = patch[:, :, 2]
            luma = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
            mean_l = float(np.mean(luma))
            if idx_p < 2:
                cheek_lumas.append(mean_l)

            # Пропускаем лоб, если он явно перекрыт тёмной чёлкой
            if idx_p == 2 and cheek_lumas and mean_l < min(cheek_lumas) * 0.58:
                continue

            # Оценка высокочастотного шума камеры (лапласиан 3x3 на 1px)
            if luma.shape[0] >= 5 and luma.shape[1] >= 5:
                lap = (
                    4.0 * luma[1:-1, 1:-1]
                    - luma[:-2, 1:-1]
                    - luma[2:, 1:-1]
                    - luma[1:-1, :-2]
                    - luma[1:-1, 2:]
                )
                sigma_noise = float(np.median(np.abs(lap))) / (0.6745 * math.sqrt(20.0))
            else:
                sigma_noise = 1.5
            noise_estimates.append(sigma_noise)

            # Биологический рельеф на среднем пространственном масштабе (поры, бугорки, акне)
            sm_fine = _box_blur_2d(luma, 1)
            sm_coarse = _box_blur_2d(luma, 4)
            detail = sm_fine - sm_coarse
            detail_std = float(np.std(detail))
            # Вычитаем вклад шума матрицы
            bio_texture = max(0.0, detail_std - sigma_noise * 0.58)
            texture_excesses.append(bio_texture)

            # Очаговые высыпания / постакне: локальные красные/тёмные пятна относительно медианы патча
            redness = r_ch - 0.55 * g_ch - 0.45 * b_ch
            red_detrend = _remove_linear_gradient(redness)
            red_med = float(np.median(red_detrend))
            luma_detrend = _remove_linear_gradient(luma)
            luma_med = float(np.median(luma_detrend))

            red_spots = (red_detrend - red_med) > max(8.5, sigma_noise * 1.9)
            dark_spots = (luma_med - luma_detrend) > max(14.5, sigma_noise * 2.6)
            spot_mask = red_spots | (dark_spots & ((red_detrend - red_med) > 3.5))
            blemish_ratios.append(float(np.mean(spot_mask)) * 100.0)

            # Однородность тона после удаления линейного градиента освещения
            cb = 128.0 - 0.168736 * r_ch - 0.331264 * g_ch + 0.5 * b_ch
            cr = 128.0 + 0.5 * r_ch - 0.418688 * g_ch - 0.081312 * b_ch
            l_res = _remove_linear_gradient(sm_fine)
            cb_res = _remove_linear_gradient(_box_blur_2d(cb, 2))
            cr_res = _remove_linear_gradient(_box_blur_2d(cr, 2))

            l_std = max(0.0, float(np.std(l_res)) - sigma_noise * 0.35)
            c_std = math.hypot(float(np.std(cb_res)), float(np.std(cr_res)))
            tone_stds.append(l_std * 0.45 + c_std * 1.45)

        if not texture_excesses or not tone_stds:
            return None

        avg_luma = float(np.mean(cheek_lumas)) if cheek_lumas else 120.0
        side_diff = abs(cheek_lumas[0] - cheek_lumas[1]) if len(cheek_lumas) == 2 else 0.0
        avg_noise = float(np.mean(noise_estimates))
        avg_bio_tex = float(np.mean(texture_excesses))
        avg_blemish = float(np.mean(blemish_ratios))
        avg_tone_std = float(np.mean(tone_stds))

        # Уверенность CV-анализа зависит от разрешения лица, экспозиции и уровня шума
        conf = 0.88
        notes = []
        if face_w < 170.0:
            conf -= 0.22
            notes.append("низкое разрешение")
        if avg_luma < 52.0:
            conf -= 0.35
            notes.append("слабое освещение")
        elif avg_luma > 228.0:
            conf -= 0.30
            notes.append("сильный пересвет")
        if avg_noise > 5.5:
            conf -= 0.22
            notes.append("шум камеры отфильтрован")
        if side_diff > 28.0:
            conf -= 0.10
            notes.append("боковой свет скомпенсирован")
        if not notes:
            notes.append("ровный свет")
        confidence = round(max(0.20, min(0.92, conf)), 2)

        # Перевод CV-метрик в честную шкалу 1.8..7.5
        # Текстура: ровная чистая кожа ~ bio_tex 1.8..3.2, blemish < 1.2% -> 6.0..7.2
        tex_penalty = max(0.0, avg_bio_tex - 1.6) * 0.42 + avg_blemish * 0.24
        texture_score = round(max(1.8, min(7.4, 7.15 - tex_penalty)), 1)

        # Тон: ровный пигмент ~ tone_std 3.2..5.5 -> 5.8..7.1
        tone_penalty = max(0.0, avg_tone_std - 3.0) * 0.36 + avg_blemish * 0.12
        tone_score = round(max(2.0, min(7.4, 7.15 - tone_penalty)), 1)

        # 3. Анализ тёмных кругов: сравниваем подглазничную полосу строго с верхней щекой под ней
        ue_drops = []
        ue_tints = []
        for eye_low_idx, cheek_hi_idx in ((145, 118), (374, 347)):
            eye_y = float(pts_px[eye_low_idx][1])
            chk_y = float(pts_px[cheek_hi_idx][1])
            cx = float(pts_px[eye_low_idx][0])
            dy = max(6.0, chk_y - eye_y)

            ue_patch = _extract_patch(rgb_np, cx, eye_y + dy * 0.42, face_w * 0.065, max(5.0, dy * 0.24))
            ref_patch = _extract_patch(rgb_np, cx, chk_y + dy * 0.25, face_w * 0.075, max(6.0, dy * 0.30))
            if ue_patch is not None and ref_patch is not None:
                ue_l = float(np.median(0.299 * ue_patch[:, :, 0] + 0.587 * ue_patch[:, :, 1] + 0.114 * ue_patch[:, :, 2]))
                ref_l = float(np.median(0.299 * ref_patch[:, :, 0] + 0.587 * ref_patch[:, :, 1] + 0.114 * ref_patch[:, :, 2]))
                if ref_l > 25.0:
                    drop_pct = ((ref_l - ue_l) / ref_l) * 100.0
                    ue_drops.append(drop_pct)
                    # Сине-фиолетовый подтон под глазом относительно щеки
                    ue_blue = float(np.median(ue_patch[:, :, 2] - ue_patch[:, :, 0]))
                    ref_blue = float(np.median(ref_patch[:, :, 2] - ref_patch[:, :, 0]))
                    ue_tints.append(max(0.0, ue_blue - ref_blue))

        undereye_score = None
        undereye_drop_pct = 0.0
        if ue_drops:
            # Берём более освещённую сторону (min drop), чтобы не штрафовать тень от носа/света
            undereye_drop_pct = round(float(min(ue_drops) * 0.65 + np.mean(ue_drops) * 0.35), 1)
            avg_tint = float(np.mean(ue_tints)) if ue_tints else 0.0
            # Естественный перепад 3–5% — абсолютная норма
            eff_drop = max(0.0, undereye_drop_pct - 4.0)
            ue_pen = eff_drop * 0.145 + max(0.0, avg_tint - 3.0) * 0.09
            undereye_score = round(max(2.0, min(7.4, 7.05 - ue_pen)), 1)

        return {
            "texture_score": texture_score,
            "tone_score": tone_score,
            "undereye_score": undereye_score,
            "blemish_pct": round(avg_blemish, 1),
            "undereye_drop_pct": undereye_drop_pct,
            "confidence": confidence,
            "lighting_note": ", ".join(notes),
        }
    except Exception as e:
        log_error(f"Ошибка analyze_skin_cv: {e}")
        return None


def _classify_face_shape(face_h, bizygomatic, jaw_w, forehead_w, chin_w):
    if bizygomatic <= 1e-5:
        return "Овальное"
    hw_ratio = face_h / bizygomatic
    jaw_ratio = jaw_w / bizygomatic
    fh_ratio = forehead_w / bizygomatic
    chin_ratio = chin_w / bizygomatic

    if hw_ratio >= 1.50:
        return "Вытянутое" if jaw_ratio < 0.78 else "Прямоугольное"
    if hw_ratio <= 1.24:
        return "Квадратное" if jaw_ratio >= 0.80 else "Круглое"
    if fh_ratio < 0.78 and jaw_ratio < 0.76:
        return "Ромбовидное"
    if fh_ratio >= 0.85 and chin_ratio < 0.44 and jaw_ratio < 0.74:
        return "Сердцевидное"
    if jaw_ratio >= 0.82 and hw_ratio >= 1.34:
        return "Прямоугольное"
    if jaw_ratio >= 0.83:
        return "Квадратное"
    return "Овальное"


def analyze_face_geometry(image_bytes, gender="m"):
    """Выполняет полный 500-точечный анализ геометрии, 18-парной 3D-симметрии и CV кожи."""
    if not is_mediapipe_available() or np is None:
        return None
    try:
        with io.BytesIO(image_bytes) as bio, Image.open(bio) as img:
            rgb_img = img.convert("RGB")
            w, h = rgb_img.size
            rgb_np = np.asarray(rgb_img, dtype=np.uint8)

        landmarks = _detect_raw_landmarks(rgb_np)
        if not landmarks or len(landmarks) < 468:
            return None

        pts_norm = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float64)
        pts_px = np.column_stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h, pts_norm[:, 2] * w])

        pose = _estimate_head_pose(pts_px)
        # Если это явный профиль (>36° поворота), анфасную сетку не применяем
        if abs(pose["yaw"]) > 36.0:
            return None

        aligned = _align_points_3d(pts_px, pose)

        # Ключевые анатомические расстояния на 3D-выровненном лице
        def dist2d(i, j):
            return float(np.linalg.norm(aligned[i][:2] - aligned[j][:2]))

        # Центры глаз (по радужке 468/473 или углам глаз)
        if len(aligned) >= 474:
            left_eye_c = aligned[468][:2]
            right_eye_c = aligned[473][:2]
        else:
            left_eye_c = 0.5 * (aligned[33][:2] + aligned[133][:2])
            right_eye_c = 0.5 * (aligned[263][:2] + aligned[362][:2])

        ipd = max(1.0, float(np.linalg.norm(right_eye_c - left_eye_c)))
        eye_y = 0.5 * (float(left_eye_c[1]) + float(right_eye_c[1]))

        # Верхняя губа, нос, подбородок, брови
        upper_lip_top_y = float(aligned[0][1])
        upper_lip_bot_y = float(aligned[13][1])
        lower_lip_bot_y = float(aligned[17][1])
        nose_base_y = float(aligned[2][1])
        brow_mid_y = float(0.5 * (aligned[105][1] + aligned[334][1]))
        chin_y = float(aligned[152][1])
        top_lm_y = float(aligned[10][1])

        midface_h = max(1.0, upper_lip_top_y - eye_y)
        midface_ratio = ipd / midface_h

        bizygomatic = max(1.0, dist2d(234, 454))
        upper_face_h = max(1.0, upper_lip_top_y - brow_mid_y)
        fwhr = bizygomatic / upper_face_h

        # Кантальный тилт (средний угол от внутреннего угла к наружному)
        # На фото левый глаз человека справа или слева в зависимости от зеркалирования;
        # MediaPipe: 33 — левый наружный (обычно меньший x), 133 — левый внутренний;
        # 362 — правый внутренний, 263 — правый наружный (больший x).
        l_in, l_out = aligned[133][:2], aligned[33][:2]
        r_in, r_out = aligned[362][:2], aligned[263][:2]
        # Положительный тилт = наружный угол ВЫШЕ внутреннего (y меньше)
        tilt_l = math.degrees(math.atan2(float(l_in[1] - l_out[1]), max(1.0, abs(float(l_out[0] - l_in[0])))))
        tilt_r = math.degrees(math.atan2(float(r_in[1] - r_out[1]), max(1.0, abs(float(r_out[0] - r_in[0])))))
        canthal_tilt = 0.5 * (tilt_l + tilt_r)

        esr = ipd / bizygomatic

        philtrum_h = max(1.0, upper_lip_top_y - nose_base_y)
        chin_h = max(1.0, chin_y - lower_lip_bot_y)
        chin_philtrum = chin_h / philtrum_h

        mid_third = max(1.0, nose_base_y - brow_mid_y)
        lower_third = max(1.0, chin_y - nose_base_y)
        mid_to_lower = mid_third / lower_third

        # Оценка верхней трети (с учётом смещения линии роста волос над точкой 10)
        raw_face_h = max(1.0, chin_y - top_lm_y)
        est_hairline_y = top_lm_y - raw_face_h * 0.14
        upper_third = max(1.0, brow_mid_y - est_hairline_y)
        upper_to_mid = upper_third / mid_third

        intercanthal = max(1.0, dist2d(133, 362))
        nose_w = max(1.0, dist2d(48, 278))
        mouth_w = max(1.0, dist2d(61, 291))
        nose_intercanthal = nose_w / intercanthal
        nose_mouth = nose_w / mouth_w

        lip_h = max(1.0, lower_lip_bot_y - upper_lip_top_y)
        lip_fullness = lip_h / mouth_w

        eye_open_l = max(1.0, abs(float(aligned[145][1] - aligned[159][1])))
        eye_open_r = max(1.0, abs(float(aligned[374][1] - aligned[386][1])))
        eye_w_avg = 0.5 * (dist2d(33, 133) + dist2d(263, 362))
        brow_gap_l = max(0.0, float(aligned[159][1] - aligned[105][1]))
        brow_gap_r = max(0.0, float(aligned[386][1] - aligned[334][1]))
        brow_to_eye = (0.5 * (brow_gap_l + brow_gap_r)) / max(1.0, eye_w_avg)

        jaw_w = max(1.0, dist2d(172, 397))
        forehead_w = max(1.0, dist2d(54, 284))
        chin_w = max(1.0, dist2d(148, 377))
        jaw_to_cheek = jaw_w / bizygomatic

        full_face_h = max(1.0, chin_y - est_hairline_y)
        face_shape = _classify_face_shape(full_face_h, bizygomatic, jaw_w, forehead_w, chin_w)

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
        sym_pct, sym_status, sym_tone, sym_zones = _compute_18pair_symmetry(aligned, pose)

        prop_score = compute_geometry_biometric_score(
            metrics,
            sym_pct,
            jaw_to_cheek=jaw_to_cheek,
            upper_to_mid=upper_to_mid,
            gender=gender,
        )

        skin_cv = analyze_skin_cv(rgb_np, pts_px)
        mesh_pts = _build_500_mesh_points(pts_norm)

        xs = [p[0] for p in mesh_pts]
        ys = [p[1] for p in mesh_pts]
        face_bbox = (
            max(0.0, min(xs)),
            max(0.0, min(ys)),
            min(1.0, max(xs)),
            min(1.0, max(ys)),
        )

        return {
            "source": "mediapipe",
            "points_count": len(mesh_pts),
            "metrics": metrics,
            "symmetry_pct": sym_pct,
            "symmetry_status": sym_status,
            "symmetry_tone": sym_tone,
            "symmetry_zones": sym_zones,
            "face_shape": face_shape,
            "jaw_to_cheek": round(jaw_to_cheek, 3),
            "upper_to_mid": round(upper_to_mid, 3),
            "prop_score": prop_score,
            "skin_cv": skin_cv,
            "pose": {k: round(v, 1) for k, v in pose.items()},
            "face_bbox": face_bbox,
            "mesh_pts": mesh_pts,
        }
    except Exception as e:
        log_error(f"Ошибка analyze_face_geometry: {e}")
        return None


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


def _tone_by_status(status):
    s = (status or "").lower()
    if "идеал" in s and "далеко" not in s:
        return "green"
    if "норм" in s:
        return "blue"
    if "рост" in s:
        return "amber"
    return "red"


def extract_visual_geometry(raw_part1, gender="m"):
    """Извлекает визуальные пропорции из ответа Gemini, если MediaPipe не смог построить сетку."""
    if not raw_part1:
        return None
    specs = get_visual_prop_specs(gender)
    metrics = []
    for name, norm_label in specs:
        m = re.search(
            rf"(?im)^PROP\s*\|\s*{re.escape(name)}\s*\|\s*(.+)$",
            raw_part1,
        )
        if m:
            st = re.sub(r"[\[\]]", "", m.group(1)).strip()
            if st:
                metrics.append(
                    {
                        "name": name,
                        "norm": norm_label,
                        "value": None,
                        "display": "",
                        "status": st[:20],
                        "tone": _tone_by_status(st),
                    }
                )

    m_shape = re.search(r"(?im)^Форма\s+лица[:\s]+([А-Яа-яЁё\-]+)", raw_part1)
    face_shape = m_shape.group(1).strip().capitalize() if m_shape else ""

    m_sym = re.search(r"(?im)^Симметрия[:\s]+(\d{2}(?:[.,]\d+)?)\s*%", raw_part1)
    sym_pct = None
    if m_sym:
        try:
            sym_pct = max(70.0, min(98.0, float(m_sym.group(1).replace(",", "."))))
        except ValueError:
            sym_pct = None

    if not metrics and sym_pct is None and not face_shape:
        return None

    sym_pct = sym_pct if sym_pct is not None else 89.0
    if sym_pct >= 94.0:
        sym_status, sym_tone = "Идеал", "green"
    elif sym_pct >= 88.0:
        sym_status, sym_tone = "В норме", "blue"
    else:
        sym_status, sym_tone = "Зона роста", "amber"

    return {
        "source": "visual",
        "points_count": 0,
        "metrics": metrics,
        "symmetry_pct": round(sym_pct, 1),
        "symmetry_status": sym_status,
        "symmetry_tone": sym_tone,
        "symmetry_zones": {},
        "face_shape": face_shape,
        "prop_score": None,
        "skin_cv": None,
        "face_bbox": None,
        "mesh_pts": None,
    }


def _find_font_path(bold=False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def get_font(size, bold=False):
    key = (int(size), bool(bold))
    with _font_lock:
        if key in _font_cache:
            return _font_cache[key]
        path = _find_font_path(bold=bold)
        try:
            font = ImageFont.truetype(path, size=int(size)) if path else ImageFont.load_default(size=int(size))
        except Exception:
            font = ImageFont.load_default()
        _font_cache[key] = font
        return font


def _draw_mesh_on_portrait(img_rgba, mesh_pts_crop):
    """Рисует аккуратную полупрозрачную биометрическую сетку 500 точек поверх портрета."""
    if not mesh_pts_crop or len(mesh_pts_crop) < 468:
        return img_rgba
    overlay = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Основные анатомические контуры для красивой и читаемой сетки
    contours = [
        # Овал лица и челюсти
        [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
         148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
        # Линия роста волос (синтетические точки 478..486)
        [478, 479, 480, 481, 482, 483, 484, 485, 486],
        # Срединный пояс лба (487..495)
        [487, 488, 489, 490, 491, 492, 493, 494, 495],
        # Левая и правая бровь
        [70, 63, 105, 66, 107],
        [300, 293, 334, 296, 336],
        # Глаза
        [33, 160, 159, 158, 133, 153, 145, 144, 33],
        [263, 387, 386, 385, 362, 380, 374, 373, 263],
        # Нос и центральная ось
        [482, 10, 151, 9, 168, 6, 197, 195, 5, 4, 1, 2, 164, 0, 17, 152],
        [48, 64, 2, 294, 278],
        # Губы
        [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 61],
        # Зигоматические и поперечные ребра
        [234, 116, 101, 2, 330, 345, 454],
        [172, 135, 61, 291, 364, 397],
        [54, 478],
        [284, 486],
        [103, 479],
        [332, 485],
        [67, 480],
        [297, 484],
        [109, 481],
        [338, 483],
    ]
    n = len(mesh_pts_crop)
    line_col = (147, 197, 253, 88)
    for seq in contours:
        pts = [mesh_pts_crop[i] for i in seq if i < n]
        if len(pts) >= 2:
            od.line(pts, fill=line_col, width=1)

    # Рисуем 500 биометрических точек (опорные чуть ярче)
    key_nodes = {10, 152, 234, 454, 172, 397, 33, 133, 263, 362, 1, 2, 48, 278, 61, 291, 105, 334, 482}
    for idx, (px, py) in enumerate(mesh_pts_crop):
        if idx in key_nodes:
            od.ellipse((px - 2.0, py - 2.0, px + 2.0, py + 2.0), fill=(224, 242, 254, 215))
        elif idx % 2 == 0 or idx >= 478:
            od.ellipse((px - 1.1, py - 1.1, px + 1.1, py + 1.1), fill=(191, 219, 254, 135))

    return Image.alpha_composite(img_rgba, overlay)


def crop_portrait_with_mesh(image_bytes, size, geom=None):
    """Обрезает квадратный портрет по центру лица и накладывает 500-точечную сетку."""
    with io.BytesIO(image_bytes) as bio, Image.open(bio) as src:
        img = src.convert("RGBA")
        w, h = img.size

        bbox = (geom or {}).get("face_bbox")
        if bbox:
            x0, y0, x1, y1 = bbox
            fcx = (x0 + x1) * 0.5 * w
            fcy = (y0 + y1) * 0.49 * h
            fw = (x1 - x0) * w
            fh = (y1 - y0) * h
            side = min(w, h, max(fw * 1.95, fh * 1.68, min(w, h) * 0.55))
        else:
            side = min(w, h)
            fcx, fcy = w * 0.5, h * 0.44

        left = max(0.0, min(w - side, fcx - side * 0.5))
        top = max(0.0, min(h - side, fcy - side * 0.47))
        box = (int(left), int(top), int(left + side), int(top + side))
        cropped = img.crop(box).resize((size, size), Image.Resampling.LANCZOS)

        mesh_pts = (geom or {}).get("mesh_pts")
        if mesh_pts:
            scale_x = size / max(1.0, float(box[2] - box[0]))
            scale_y = size / max(1.0, float(box[3] - box[1]))
            mapped = [((px * w - box[0]) * scale_x, (py * h - box[1]) * scale_y) for px, py in mesh_pts]
            cropped = _draw_mesh_on_portrait(cropped, mapped)

        mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, size, size), radius=18, fill=255)
        out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        out.paste(cropped, (0, 0), mask)
        return out


def _pill_card(draw, x, y, w, h, text, font, bg, border, fg):
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=bg, outline=border, width=1)
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.text((x + (w - tw) / 2.0, y + (h - th) / 2.0 - bb[1]), text, font=font, fill=fg)


def _tone_palette(tone):
    if tone == "green":
        return (13, 52, 41, 255), (22, 92, 68, 255), (52, 211, 153, 255)
    if tone == "amber":
        return (56, 40, 16, 255), (104, 72, 24, 255), (251, 191, 36, 255)
    if tone == "red":
        return (62, 22, 30, 255), (118, 38, 52, 255), (251, 113, 133, 255)
    return (19, 36, 66, 255), (36, 68, 122, 255), (96, 165, 250, 255)


def _score_bar_color(val):
    if val >= 5.5:
        return (52, 211, 153, 255)
    if val >= 3.8:
        return (76, 141, 255, 255)
    if val >= 2.8:
        return (245, 158, 11, 255)
    return (244, 63, 94, 255)


def _wrap_card_text(draw, text, font, max_w, max_lines=2):
    words = (text or "").split()
    lines = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
                if len(lines) >= max_lines:
                    cur = ""
                    break
            cur = w
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if lines and draw.textlength(lines[-1], font=font) > max_w:
        s = lines[-1]
        while s and draw.textlength(s + "…", font=font) > max_w:
            s = s[:-1]
        lines[-1] = s + "…"
    return lines


def _calc_psl_percentile(score):
    z = (float(score) - 3.95) / 0.95
    pct = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))) * 100.0
    return max(1, min(99, int(round(pct))))


def _draw_small_ring(draw, cx, cy, r, ratio, val_txt, label_txt, col):
    ratio = max(0.0, min(1.0, float(ratio)))
    box = (cx - r, cy - r, cx + r, cy + r)
    draw.arc(box, start=0, end=360, fill=(30, 38, 56, 255), width=7)
    if ratio > 0.01:
        draw.arc(box, start=-90, end=-90 + int(360 * ratio), fill=col, width=7)

    fv = get_font(20, bold=True)
    bb = draw.textbbox((0, 0), val_txt, font=fv)
    draw.text((cx - (bb[2] - bb[0]) / 2.0, cy - (bb[3] - bb[1]) / 2.0 - bb[1]), val_txt, font=fv, fill=(248, 250, 252, 255))

    fl = get_font(12, bold=False)
    lb = draw.textbbox((0, 0), label_txt, font=fl)
    draw.text((cx - (lb[2] - lb[0]) / 2.0, cy + r + 10), label_txt, font=fl, fill=(148, 163, 184, 255))


def _draw_harmony_radar(base_img, cx, cy, radius, labels, values):
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    n = len(labels)
    if n < 3:
        return base_img

    for frac in (0.33, 0.66, 1.0):
        ring = [
            (
                cx + radius * frac * math.cos(-math.pi / 2 + 2 * math.pi * i / n),
                cy + radius * frac * math.sin(-math.pi / 2 + 2 * math.pi * i / n),
            )
            for i in range(n)
        ]
        od.polygon(ring, outline=(38, 47, 68, 210))

    fl = get_font(12, bold=False)
    poly = []
    for i, lbl in enumerate(labels):
        ang = -math.pi / 2 + 2 * math.pi * i / n
        ca, sa = math.cos(ang), math.sin(ang)
        od.line((cx, cy, cx + radius * ca, cy + radius * sa), fill=(38, 47, 68, 180), width=1)

        frac = max(0.15, min(1.0, float(values[i]) / 8.0))
        poly.append((cx + radius * frac * ca, cy + radius * frac * sa))

        bb = od.textbbox((0, 0), lbl, font=fl)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        lx = cx + (radius + 17) * ca
        ly = cy + (radius + 15) * sa
        if ca < -0.35:
            tx = lx - lw
        elif ca > 0.35:
            tx = lx
        else:
            tx = lx - lw / 2.0
        ty = ly - lh / 2.0 - bb[1]
        od.text((tx, ty), lbl, font=fl, fill=(148, 163, 184, 255))

    od.polygon(poly, fill=(76, 141, 255, 68), outline=(96, 165, 250, 240))
    for px, py in poly:
        od.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(191, 219, 254, 255))
    return Image.alpha_composite(base_img, overlay)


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
):
    g = normalize_gender(gender)
    cfg = get_gender_config(g)

    if params is None or final_score is None:
        parsed = extract_metrics_fallback(scores_text, gender=g) or {}
        params = params if params is not None else (parsed.get("params") or {})
        final_score = final_score if final_score is not None else float(parsed.get("final_score") or 4.0)
        category = category or parsed.get("category") or category_by_score(final_score, gender=g)
        verdict = verdict if verdict is not None else (parsed.get("verdict") or "")

    category = (category or category_by_score(final_score, gender=g)).upper()
    verdict = (verdict or "").strip()

    W, H = 900, 1148
    BG = (11, 13, 19, 255)
    CARD = (17, 20, 28, 255)
    BORDER = (31, 38, 53, 255)
    WHITE = (248, 250, 252, 255)
    MUTED = (139, 149, 169, 255)

    canvas = Image.new("RGBA", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    # Шапка
    draw.text((28, 24), "ADONIS PSL", font=get_font(22, bold=True), fill=WHITE)
    b_bg = (42, 24, 54, 255) if g == "f" else (19, 36, 66, 255)
    b_bd = (116, 58, 152, 255) if g == "f" else (36, 68, 122, 255)
    b_fg = (216, 180, 254, 255) if g == "f" else (96, 165, 250, 255)
    _pill_card(draw, 174, 24, 140, 26, cfg["badge"], get_font(11, bold=True), b_bg, b_bd, b_fg)

    wm = f"@{bot_username}" if bot_username else "ADONIS PSL"
    wm_f = get_font(14, bold=False)
    draw.text((W - 28 - draw.textlength(wm, font=wm_f), 28), wm, font=wm_f, fill=MUTED)

    # Верхняя левая карточка (портрет + сетка)
    draw.rounded_rectangle((28, 68, 348, 388), radius=20, fill=CARD, outline=BORDER, width=1)
    portrait = crop_portrait_with_mesh(image_bytes, 296, geom=geom)
    canvas.alpha_composite(portrait, (40, 80))
    draw = ImageDraw.Draw(canvas)

    face_shape = (geom or {}).get("face_shape") or ""
    if face_shape:
        f_sh = get_font(13, bold=True)
        sw = int(draw.textlength(face_shape, font=f_sh)) + 24
        draw.rounded_rectangle(
            (52, 336, 52 + sw, 364),
            radius=14,
            fill=(10, 14, 22, 225),
            outline=(56, 70, 96, 220),
            width=1,
        )
        draw.text((64, 342), face_shape, font=f_sh, fill=WHITE)

    # Верхняя правая карточка (итоговая оценка + 3 кольца)
    draw.rounded_rectangle((364, 68, 872, 388), radius=20, fill=CARD, outline=BORDER, width=1)
    draw.text((390, 90), "ОБЩАЯ ОЦЕНКА", font=get_font(12, bold=True), fill=MUTED)

    f_big = get_font(56, bold=True)
    f_sl = get_font(26, bold=False)
    sc_str = f"{float(final_score):.1f}"
    draw.text((390, 110), sc_str, font=f_big, fill=WHITE)
    sc_w = draw.textlength(sc_str, font=f_big)
    draw.text((390 + sc_w + 4, 138), "/8", font=f_sl, fill=(100, 116, 139, 255))

    f_cat = get_font(14, bold=True)
    cat_w = min(260, max(120, int(draw.textlength(category, font=f_cat)) + 30))
    cat_x = int(390 + sc_w + 48)
    if cat_x + cat_w > 850:
        cat_x = 850 - cat_w
    cat_tone = "green" if final_score >= 5.5 else "blue"
    c_bg, c_bd, c_fg = _tone_palette(cat_tone)
    _pill_card(draw, cat_x, 128, cat_w, 32, category, f_cat, c_bg, c_bd, c_fg)

    pct = _calc_psl_percentile(final_score)
    draw.text(
        (390, 178),
        f"Выше, чем у {pct} из 100",
        font=get_font(15, bold=True),
        fill=(96, 165, 250, 255),
    )

    fv = get_font(14, bold=False)
    v_lines = _wrap_card_text(draw, verdict or "Биометрический анализ пропорций и анатомии лица.", fv, 452, max_lines=2)
    for i, line in enumerate(v_lines):
        draw.text((390, 204 + i * 20), line, font=fv, fill=(203, 213, 225, 255))

    sym_pct = (geom or {}).get("symmetry_pct")
    skin_vals = [params[k] for k in ("Текстура кожи", "Тон кожи", "Тёмные круги") if k in params]
    skin_avg = sum(skin_vals) / len(skin_vals) if skin_vals else float(final_score)
    harm_val = float(params.get("Гармония", final_score))

    if sym_pct is not None:
        r1_txt, r1_rat, r1_lbl = f"{sym_pct:.0f}%", sym_pct / 100.0, "Симметрия"
    else:
        pv = float(params.get("Пропорции", final_score))
        r1_txt, r1_rat, r1_lbl = f"{pv:.1f}", pv / 8.0, "Пропорции"

    _draw_small_ring(draw, 464, 310, 38, r1_rat, r1_txt, r1_lbl, (76, 141, 255, 255))
    _draw_small_ring(draw, 618, 310, 38, skin_avg / 8.0, f"{skin_avg:.1f}", "Состояние кожи", (56, 189, 248, 255))
    _draw_small_ring(draw, 772, 310, 38, harm_val / 8.0, f"{harm_val:.1f}", "Гармония черт", (129, 140, 248, 255))

    # Нижняя левая карточка (оценки по чертам)
    draw.rounded_rectangle((28, 408, 434, 1094), radius=20, fill=CARD, outline=BORDER, width=1)
    draw.text((52, 430), "ОЦЕНКИ ПО ЧЕРТАМ", font=get_font(12, bold=True), fill=MUTED)

    f_lbl = get_font(15, bold=False)
    f_num = get_font(15, bold=True)
    keys = cfg["ordered_card_keys"]
    row_step = 48 if len(keys) <= 13 else 44
    cur_y = 468

    for key in keys:
        if key == "__SYMMETRY__":
            draw.text((52, cur_y), "Симметрия", font=f_lbl, fill=(226, 232, 240, 255))
            if sym_pct is not None:
                s_txt = f"{sym_pct:.0f}%"
                s_st = (geom or {}).get("symmetry_status") or "В норме"
                s_tn = (geom or {}).get("symmetry_tone") or "blue"
            else:
                s_txt, s_st, s_tn = "—", "Визуально", "blue"
            draw.text((196, cur_y), s_txt, font=f_num, fill=(96, 165, 250, 255))
            pb, pbd, pfg = _tone_palette(s_tn)
            _pill_card(draw, 260, cur_y - 3, 148, 26, s_st, get_font(12, bold=True), pb, pbd, pfg)
            cur_y += row_step
            continue

        val = float(params.get(key, final_score))
        bcol = _score_bar_color(val)
        draw.text((52, cur_y), key, font=f_lbl, fill=(226, 232, 240, 255))
        draw.text((198, cur_y), f"{val:.1f}", font=f_num, fill=bcol)

        bx0, bx1 = 258, 408
        draw.rounded_rectangle((bx0, cur_y + 5, bx1, cur_y + 15), radius=5, fill=(28, 35, 51, 255))
        fw = max(10, int((bx1 - bx0) * max(0.0, min(1.0, val / 8.0))))
        draw.rounded_rectangle((bx0, cur_y + 5, bx0 + fw, cur_y + 15), radius=5, fill=bcol)
        cur_y += row_step

    # Нижняя правая верхняя карточка (Пропорции 500 точек)
    draw.rounded_rectangle((450, 408, 872, 826), radius=20, fill=CARD, outline=BORDER, width=1)
    pts_cnt = (geom or {}).get("points_count") or 0
    prop_title = f"ПРОПОРЦИИ ({pts_cnt} ТОЧЕК)" if pts_cnt > 0 else "ПРОПОРЦИИ ЛИЦА"
    draw.text((472, 430), prop_title, font=get_font(12, bold=True), fill=MUTED)

    g_metrics = (geom or {}).get("metrics") or []
    if not g_metrics:
        g_metrics = [
            {"name": n, "norm": nm, "display": "", "status": "В норме", "tone": "blue"}
            for n, nm in get_visual_prop_specs(g)
        ]

    f_pn = get_font(13, bold=True)
    f_pnorm = get_font(10, bold=False)
    f_pval = get_font(13, bold=True)
    f_pst = get_font(11, bold=True)

    py = 462
    for m in g_metrics[:10]:
        draw.text((472, py), m["name"], font=f_pn, fill=(226, 232, 240, 255))
        draw.text((472, py + 16), m.get("norm", ""), font=f_pnorm, fill=(100, 116, 139, 255))

        disp = m.get("display") or ""
        if disp:
            dw = draw.textlength(disp, font=f_pval)
            draw.text((714 - dw, py + 5), disp, font=f_pval, fill=WHITE)

        pb, pbd, pfg = _tone_palette(m.get("tone", "blue"))
        _pill_card(draw, 728, py + 2, 124, 24, m.get("status", "В норме"), f_pst, pb, pbd, pfg)
        py += 36

    # Нижняя правая нижняя карточка (Радар Гармония)
    draw.rounded_rectangle((450, 842, 872, 1094), radius=20, fill=CARD, outline=BORDER, width=1)
    draw.text((472, 862), "ГАРМОНИЯ", font=get_font(12, bold=True), fill=MUTED)

    radar_labels = ["Глаза", "Брови", "Губы", "Нос", "Пропорции", "Скулы", "Подбородок", "Кожа"]
    radar_vals = [
        float(params.get("Глаза", final_score)),
        float(params.get("Брови", final_score)),
        float(params.get("Губы", final_score)),
        float(params.get("Нос", final_score)),
        float(params.get("Пропорции", final_score)),
        float(params.get("Скулы", final_score)),
        float(params.get("Подбородок", final_score)),
        float(skin_avg),
    ]
    canvas = _draw_harmony_radar(canvas, 661, 982, 74, radar_labels, radar_vals)
    draw = ImageDraw.Draw(canvas)

    # Подвал
    f_foot = get_font(12, bold=False)
    foot_txt = f"ADONIS PSL  •  BIOMETRIC FACE ANALYSIS  •  {wm}"
    fw_t = draw.textlength(foot_txt, font=f_foot)
    draw.text(((W - fw_t) / 2.0, 1112), foot_txt, font=f_foot, fill=(100, 116, 139, 255))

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
    final_score = float(final_score or 4.0)
    category = (category or category_by_score(final_score, gender=g)).upper()
    verdict = (verdict or "").strip()

    W, H = 900, 820
    BG = (11, 13, 19, 255)
    CARD = (17, 20, 28, 255)
    BORDER = (31, 38, 53, 255)
    WHITE = (248, 250, 252, 255)
    MUTED = (139, 149, 169, 255)

    canvas = Image.new("RGBA", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((28, 24), "ADONIS PSL", font=get_font(22, bold=True), fill=WHITE)
    _pill_card(
        draw,
        174,
        24,
        174,
        26,
        cfg["profile_badge"],
        get_font(11, bold=True),
        (40, 26, 56, 255),
        (114, 64, 158, 255),
        (216, 180, 254, 255),
    )
    wm = f"@{bot_username}" if bot_username else "ADONIS PSL"
    wm_f = get_font(14, bold=False)
    draw.text((W - 28 - draw.textlength(wm, font=wm_f), 28), wm, font=wm_f, fill=MUTED)

    draw.rounded_rectangle((28, 68, 348, 388), radius=20, fill=CARD, outline=BORDER, width=1)
    portrait = crop_portrait_with_mesh(image_bytes, 296, geom=None)
    canvas.alpha_composite(portrait, (40, 80))
    draw = ImageDraw.Draw(canvas)

    draw.rounded_rectangle((364, 68, 872, 388), radius=20, fill=CARD, outline=BORDER, width=1)
    draw.text((390, 94), "ОЦЕНКА БОКОВОГО ПРОФИЛЯ", font=get_font(12, bold=True), fill=MUTED)

    f_big = get_font(64, bold=True)
    f_sl = get_font(28, bold=False)
    sc_str = f"{final_score:.1f}"
    draw.text((390, 122), sc_str, font=f_big, fill=WHITE)
    sc_w = draw.textlength(sc_str, font=f_big)
    draw.text((390 + sc_w + 6, 156), "/8", font=f_sl, fill=(100, 116, 139, 255))

    f_cat = get_font(15, bold=True)
    cat_w = min(280, max(120, int(draw.textlength(category, font=f_cat)) + 34))
    c_bg, c_bd, c_fg = _tone_palette("green" if final_score >= 5.5 else "blue")
    _pill_card(draw, 390, 206, cat_w, 34, category, f_cat, c_bg, c_bd, c_fg)

    pct = _calc_psl_percentile(final_score)
    draw.text((390, 256), f"Выше, чем у {pct} из 100", font=get_font(16, bold=True), fill=(96, 165, 250, 255))

    fv = get_font(15, bold=False)
    for i, line in enumerate(_wrap_card_text(draw, verdict or "Структурная оценка проекций профиля.", fv, 452, max_lines=3)):
        draw.text((390, 288 + i * 22), line, font=fv, fill=(203, 213, 225, 255))

    draw.rounded_rectangle((28, 408, 872, 766), radius=20, fill=CARD, outline=BORDER, width=1)
    draw.text((54, 430), "СТРУКТУРА БОКОВОГО ПРОФИЛЯ", font=get_font(12, bold=True), fill=MUTED)

    f_lbl = get_font(17, bold=False)
    f_num = get_font(17, bold=True)
    cy = 470
    for label, _, _ in cfg["profile_param_rules"]:
        val = float(params.get(label, final_score))
        bcol = _score_bar_color(val)
        draw.text((54, cy), label, font=f_lbl, fill=(226, 232, 240, 255))
        draw.text((392, cy), f"{val:.1f}/8", font=f_num, fill=bcol)

        bx0, bx1 = 480, 842
        draw.rounded_rectangle((bx0, cy + 6, bx1, cy + 18), radius=6, fill=(28, 35, 51, 255))
        fw = max(12, int((bx1 - bx0) * max(0.0, min(1.0, val / 8.0))))
        draw.rounded_rectangle((bx0, cy + 6, bx0 + fw, cy + 18), radius=6, fill=bcol)
        cy += 48

    f_foot = get_font(12, bold=False)
    foot_txt = f"ADONIS PSL  •  SIDE PROFILE PRO  •  {wm}"
    draw.text(((W - draw.textlength(foot_txt, font=f_foot)) / 2.0, 786), foot_txt, font=f_foot, fill=(100, 116, 139, 255))

    with io.BytesIO() as out_buf:
        canvas.convert("RGB").save(out_buf, format="JPEG", quality=92, subsampling=0)
        return out_buf.getvalue()


def _build_key_model_candidates():
    global _key_index
    models = get_active_models()
    now = time.time()
    with _key_lock:
        n_keys = len(API_KEYS)
        start = _key_index % max(1, n_keys)
        _key_index = (_key_index + 1) % max(1, n_keys)
        ordered_keys = API_KEYS[start:] + API_KEYS[:start]

        ready = []
        fallback = []
        for model in models:
            m_cd = _model_blocked_until.get(model, 0.0)
            for key in ordered_keys:
                k_cd = _key_blocked_until.get(key, 0.0)
                p_cd = _pair_blocked_until.get((key, model), 0.0)
                if now >= max(m_cd, k_cd, p_cd):
                    ready.append((key, model))
                else:
                    fallback.append((max(m_cd, k_cd, p_cd), key, model))

    if ready:
        return ready
    fallback.sort(key=lambda item: item[0])
    return [(k, m) for _, k, m in fallback[:4]]


def _set_cooldown(key, model, status_code):
    now = time.time()
    with _key_lock:
        if status_code == 404:
            _model_blocked_until[model] = now + 900.0
        elif status_code in (401, 403):
            _key_blocked_until[key] = now + 600.0
        elif status_code == 429:
            _pair_blocked_until[(key, model)] = now + 45.0
        elif status_code >= 500:
            _pair_blocked_until[(key, model)] = now + 15.0


def _call_gemini_raw(parts, temperature=0.0, max_tokens=2048):
    candidates = _build_key_model_candidates()
    if not candidates:
        return None, "Нет доступных API-ключей или моделей Gemini."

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
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ],
    }

    last_err = "Нет ответа от сервера ИИ."
    sess = _get_gemini_session()

    for key, model in candidates:
        url = f"{GEMINI_BASE_URL}/v1beta/models/{model}:generateContent?key={key}"
        try:
            resp = sess.post(url, json=payload, timeout=(12, 75))
            if resp.status_code != 200:
                _set_cooldown(key, model, resp.status_code)
                short_body = (resp.text or "")[:180].replace("\n", " ")
                last_err = f"HTTP {resp.status_code} ({model}): {short_body}"
                log_error(f"Gemini error: {last_err}")
                continue

            data = resp.json()
            cands = data.get("candidates") or []
            if not cands:
                fb = data.get("promptFeedback") or {}
                last_err = f"Пустой ответ Gemini ({model}): {fb}"
                log_error(last_err)
                continue

            content = cands[0].get("content") or {}
            text_chunks = [p.get("text", "") for p in (content.get("parts") or []) if p.get("text")]
            full_text = "\n".join(text_chunks).strip()
            if full_text:
                return full_text, None

            last_err = f"Модель {model} вернула пустой текст (finishReason={cands[0].get('finishReason')})."
            log_error(last_err)
        except requests.exceptions.Timeout:
            last_err = f"Таймаут запроса к {model}."
            log_error(last_err)
        except requests.exceptions.RequestException as err:
            last_err = f"Сетевая ошибка ({model}): {type(err).__name__}"
            log_error(last_err)
        except ValueError:
            last_err = f"Некорректный JSON от {model}."
            log_error(last_err)

    return None, last_err


def call_gemini_vision(image_bytes, prompt, temperature=0.0, max_tokens=2200):
    b64 = base64.b64encode(image_bytes).decode("ascii")
    parts = [
        {"text": prompt},
        {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
    ]
    return _call_gemini_raw(parts, temperature=temperature, max_tokens=max_tokens)


def call_gemini_text(prompt, temperature=0.35, max_tokens=1800):
    parts = [{"text": prompt}]
    return _call_gemini_raw(parts, temperature=temperature, max_tokens=max_tokens)


def clean_ai_text(text):
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"^\s*#+\s*", "", s, flags=re.MULTILINE)
    s = s.replace("`", "")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _extract_param_score(text, patterns):
    for pat in patterns:
        m = re.search(
            rf"(?im)^[\s•\-*]*(?:\d+[.)]\s*)?{pat}[^0-9\n]*?(\d+(?:[.,]\d+)?)\s*/\s*8",
            text,
        )
        if m:
            try:
                return max(1.0, min(8.0, float(m.group(1).replace(",", "."))))
            except ValueError:
                continue
    return None


def _extract_verdict(text):
    m = re.search(r"(?im)^[\s•\-*]*Вердикт[:\s]+(.+)$", text)
    if not m:
        return ""
    v = clean_ai_text(m.group(1)).strip(" \"'«»")
    return v[:140]


def normalize_adult_scores(part1_text, full_text="", geom=None, gender="m"):
    """Парсит, калибрует и выравнивает оценки анфас по 500 точкам, CV кожи и правилам гармонии."""
    g = normalize_gender(gender)
    cfg = get_gender_config(g)
    raw_params = {}

    for label, patterns in cfg["param_rules"]:
        val = _extract_param_score(part1_text, patterns)
        if val is not None:
            raw_params[label] = val

    if len(raw_params) < cfg["min_params_valid"]:
        return None, None, None, None, None

    params = {k: calibrate_single_score(v) for k, v in raw_params.items()}

    # 1. Привязка «Пропорций» к реальному 500-точечному индексу MediaPipe на чистом анфасе
    if geom and geom.get("source") == "mediapipe" and geom.get("prop_score") is not None:
        pose = geom.get("pose") or {}
        if abs(float(pose.get("yaw", 0.0))) <= 12.0 and abs(float(pose.get("pitch", 0.0))) <= 12.0:
            geo_p = float(geom["prop_score"])
            if "Пропорции" in params:
                params["Пропорции"] = round(
                    max(1.0, min(8.0, params["Пропорции"] * 0.65 + geo_p * 0.35)),
                    1,
                )

    # 2. Объективная CV-коррекция кожи (защита от ложных штрафов за свет и шум матрицы)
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

    # 3. Выравнивание «Растительности» по «Гармонии» (чистое бритьё / аккуратная щетина не штрафуются)
    if g == "m" and "Растительность" in params and "Гармония" in params:
        combined_txt = f"{part1_text}\n{full_text}".lower()
        bad_beard = bool(
            re.search(
                r"(неухоженн|неряшлив|клочк|редк[а-я]+\s+бород|неровн[а-я]+\s+(?:бород|щетин))",
                combined_txt,
            )
        )
        if not bad_beard and params["Растительность"] < params["Гармония"]:
            params["Растительность"] = params["Гармония"]

    # 4. Взвешенный итог + защита от искажения второстепенными параметрами в обе стороны
    weights = cfg["param_weights"]
    w_sum = sum(params[k] * weights.get(k, 0.05) for k in params)
    w_tot = sum(weights.get(k, 0.05) for k in params)
    weighted = w_sum / max(1e-6, w_tot)

    bone_keys = [k for k in cfg["core_bone_keys"] if k in params]
    if bone_keys:
        bone_avg = sum(params[k] for k in bone_keys) / len(bone_keys)
        harm = params.get("Гармония", bone_avg)
        core_ref = bone_avg * 0.72 + harm * 0.28

        # Сильная модельная костная база не должна падать из-за мелочей
        if core_ref >= 6.0 and weighted < core_ref - 0.15:
            weighted = core_ref - 0.15
        # Слабая/обычная костная база не должна искусственно раздуваться за счёт кожи/губ
        elif bone_avg <= 4.3 and weighted > bone_avg + 0.35:
            weighted = bone_avg + 0.35

    final_score = round(max(1.0, min(8.0, weighted)), 1)
    category = category_by_score(final_score, gender=g)
    verdict = _extract_verdict(part1_text)

    ordered = [(label, params[label]) for label, _ in cfg["param_rules"] if label in params]
    lines = [f"{label}: {val:.1f}/8" for label, val in ordered]
    lines.append("")
    lines.append(f"Итоговая оценка: {final_score:.1f}/8")
    lines.append(f"Категория: {category}")
    if verdict:
        lines.append(f"Вердикт: {verdict}")

    return "\n".join(lines), final_score, category, verdict, params


def normalize_profile_scores(part1_text, gender="m"):
    """Парсит и калибрует 6 параметров бокового профиля PRO."""
    if not part1_text or "NOT_PROFILE" in part1_text.upper():
        return None, None, None, None, None

    g = normalize_gender(gender)
    cfg = get_gender_config(g)
    params = {}
    w_sum = 0.0
    w_tot = 0.0

    for label, pat, weight in cfg["profile_param_rules"]:
        val = _extract_param_score(part1_text, [pat])
        if val is not None:
            cal = calibrate_single_score(val)
            params[label] = cal
            w_sum += cal * weight
            w_tot += weight

    if len(params) < 4:
        return None, None, None, None, None

    final_score = round(max(1.0, min(8.0, w_sum / max(1e-6, w_tot))), 1)
    category = category_by_score(final_score, gender=g)
    verdict = _extract_verdict(part1_text)

    lines = [f"{label}: {params[label]:.1f}/8" for label, _, _ in cfg["profile_param_rules"] if label in params]
    lines.append("")
    lines.append(f"Итоговая оценка профиля: {final_score:.1f}/8")
    lines.append(f"Категория: {category}")
    if verdict:
        lines.append(f"Вердикт: {verdict}")

    return "\n".join(lines), final_score, category, verdict, params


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
        parts.append(clean_ai_text(full_text))
    return "\n\n".join(parts)
# ==============================================================================
# ЧАСТЬ 3 ИЗ 3: ИНТЕРФЕЙС, ОЧЕРЕДЬ СКАНОВ, ОПЛАТА, ТАРИФЫ, МОДЕРАТОРЫ, ЗАПУСК
# ==============================================================================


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


def split_long_html(text, limit=3900):
    if len(text) <= limit:
        return [text]
    chunks = []
    cur = ""
    for para in text.split("\n\n"):
        cand = f"{cur}\n\n{para}".strip() if cur else para
        if len(cand) <= limit:
            cur = cand
        else:
            if cur:
                chunks.append(cur)
            if len(para) <= limit:
                cur = para
            else:
                for i in range(0, len(para), limit):
                    chunks.append(para[i : i + limit])
                cur = ""
    if cur:
        chunks.append(cur)
    return chunks


def get_user_priority(user_id, pro_tier):
    """Чем меньше число, тем выше приоритет в очереди сканов."""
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
    kb = InlineKeyboardMarkup(row_width=2)
    kb.row(
        InlineKeyboardButton("📸 Анализ анфас", callback_data="menu:front"),
        InlineKeyboardButton("⚔️ Баттл 1 на 1", callback_data="menu:battle"),
    )
    kb.row(
        InlineKeyboardButton("📐 Профиль (PRO)", callback_data="menu:profile_scan"),
        InlineKeyboardButton("💎 Купить / PRO", callback_data="menu:buy"),
    )
    kb.row(
        InlineKeyboardButton("👤 Мой профиль", callback_data="menu:me"),
        InlineKeyboardButton("🤝 Бесплатный PRO", callback_data="menu:ref"),
    )
    kb.row(
        InlineKeyboardButton("🎁 Промокод", callback_data="menu:promo"),
        InlineKeyboardButton("📖 Шкала PSL", callback_data="menu:scale"),
    )
    if is_channel_bonus_enabled() and not is_channel_bonus_claimed(user_id):
        kb.row(
            InlineKeyboardButton(
                f"📢 +{CHANNEL_SUB_BONUS} бесплатный скан за подписку",
                callback_data="menu:channel_bonus",
            )
        )
    if is_admin(user_id):
        kb.row(InlineKeyboardButton("👑 Админ-панель", callback_data="staff:home"))
    elif is_moderator(user_id):
        kb.row(InlineKeyboardButton("🛡 Панель модератора", callback_data="staff:home"))
    return kb


def build_gender_pick_kb(mode, cur_gender="m"):
    g = normalize_gender(cur_gender)
    m_lbl = "✅ 👨 Мужчина" if g == "m" else "👨 Мужчина"
    f_lbl = "✅ 👩 Женщина" if g == "f" else "👩 Женщина"
    kb = InlineKeyboardMarkup(row_width=2)
    kb.row(
        InlineKeyboardButton(m_lbl, callback_data=f"pickg:{mode}:m"),
        InlineKeyboardButton(f_lbl, callback_data=f"pickg:{mode}:f"),
    )
    kb.row(InlineKeyboardButton("⬅️ Главное меню", callback_data="menu:home"))
    return kb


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
        f"🎯 Активная шкала: <b>{g_label} (1.0–8.0)</b>\n\n"
        "<b>Что умеет бот:</b>\n"
        "• <b>Анализ анфас</b> — 500-точечная 3D-сетка, 18-парная симметрия, CV-контроль кожи и честная PSL-оценка\n"
        "• <b>Баттл 1 на 1</b> — сравнение 2 фото по всем чертам с короной победителя\n"
        "• <b>Профиль и план роста (PRO)</b> — оценка бокового профиля и персональный план на 30 дней\n\n"
        "<i>Можешь сразу отправить фото анфас или выбрать режим кнопками ниже 👇</i>"
    )


def send_main_menu(chat_id, user_id, edit_msg_id=None):
    text = build_home_text(user_id)
    kb = build_main_menu_kb(user_id)
    if edit_msg_id:
        safe_edit_text(text, chat_id, edit_msg_id, parse_mode="HTML", reply_markup=kb)
    else:
        safe_send_message(chat_id, text, parse_mode="HTML", reply_markup=kb)


def build_buy_screen(user_id):
    promo_code, pct = get_user_active_discount(user_id)
    with _plans_lock:
        active_plans = list(PLANS.items())

    packs = [(pid, p) for pid, p in active_plans if p["type"] == "pack"]
    pros = [(pid, p) for pid, p in active_plans if p["type"] != "pack"]

    lines = ["<b>💎 Тарифы и пакеты сканов</b>\n"]
    if promo_code and pct > 0:
        lines.append(f"🎁 Активна скидка <b>-{pct}%</b> по промокоду <code>{html.escape(promo_code)}</code>!\n")

    if packs:
        lines.append("<b>⚡ Пакеты сканов (не сгорают):</b>")
        for pid, p in packs:
            pr = get_plan_pricing(pid, user_id=user_id)
            if pct > 0:
                lines.append(
                    f"• <b>{html.escape(p['title'])}</b> — <s>{pr['orig_stars']}⭐</s> <b>{pr['stars']}⭐</b> "
                    f"/ <s>{pr['orig_rub']}₽</s> <b>{pr['rub']}₽</b>"
                )
            else:
                lines.append(f"• <b>{html.escape(p['title'])}</b> — <b>{pr['stars']}⭐</b> / <b>{pr['rub']}₽</b>")
        lines.append("")

    if pros:
        lines.append("<b>👑 PRO-подписки (профиль + план роста + приоритет):</b>")
        for pid, p in pros:
            pr = get_plan_pricing(pid, user_id=user_id)
            dl = p.get("daily_limit") or (
                PRO_LIFE_DAILY_LIMIT
                if p["type"] == "pro_life"
                else (PRO7_DAILY_LIMIT if p["type"] == "pro7" else PRO30_DAILY_LIMIT)
            )
            if pct > 0:
                lines.append(
                    f"• <b>{html.escape(p['title'])}</b> ({dl}/день) — "
                    f"<s>{pr['orig_stars']}⭐</s> <b>{pr['stars']}⭐</b> / "
                    f"<s>{pr['orig_rub']}₽</s> <b>{pr['rub']}₽</b>"
                )
            else:
                lines.append(
                    f"• <b>{html.escape(p['title'])}</b> ({dl}/день) — "
                    f"<b>{pr['stars']}⭐</b> / <b>{pr['rub']}₽</b>"
                )
        lines.append("")

    pay_methods = "⭐ Telegram Stars"
    if crypto_client.is_enabled():
        pay_methods += " или 🤖 @CryptoBot (USDT / TON / BTC)"
    lines.append(f"💳 Оплата: <b>{pay_methods}</b> — активация мгновенно.")

    kb = InlineKeyboardMarkup(row_width=1)
    for pid, p in packs:
        pr = get_plan_pricing(pid, user_id=user_id)
        kb.add(
            InlineKeyboardButton(
                f"{p['title']} — {pr['stars']}⭐ / {pr['rub']}₽",
                callback_data=f"buy:plan:{pid}",
            )
        )
    for pid, p in pros:
        pr = get_plan_pricing(pid, user_id=user_id)
        kb.add(
            InlineKeyboardButton(
                f"{p['title']} — {pr['stars']}⭐ / {pr['rub']}₽",
                callback_data=f"buy:plan:{pid}",
            )
        )

    active_invs = get_active_crypto_invoices_for_user(user_id)
    if active_invs:
        kb.add(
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

    share_msg = quote("Проверь свою внешность по 500 точкам и шкале PSL 1.0–8.0 👇")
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
    lines.append(f"🎯 Шкала: <b>{g_label}</b>")
    lines.append(f"📊 Выполнено сканов: <b>{scans_cnt}</b>")
    if best_sc > 0:
        lines.append(f"🏆 Лучший балл: <b>{best_sc:.1f}/8</b> ({category_by_score(best_sc, gender=gender)})")
    if last_sc > 0:
        lines.append(f"🕒 Последний скан: <b>{last_sc:.1f}/8</b>{delta_str}")
    lines.append(f"🤝 Засчитано друзей: <b>{refs_cnt}</b> (ожидают 1-й скан: <b>{pending_refs}</b>)")
    if promo_code and pct > 0:
        lines.append(f"🎁 Активная скидка: <b>-{pct}%</b> (<code>{html.escape(promo_code)}</code>)")

    kb = InlineKeyboardMarkup(row_width=2)
    other_g = "f" if gender == "m" else "m"
    other_lbl = "👩 Переключить на Женскую" if other_g == "f" else "👨 Переключить на Мужскую"
    kb.row(InlineKeyboardButton(other_lbl, callback_data=f"setg:{other_g}"))
    kb.row(
        InlineKeyboardButton("💎 Купить / PRO", callback_data="menu:buy"),
        InlineKeyboardButton("🎁 Промокод", callback_data="menu:promo"),
    )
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


def build_post_scan_kb(photo_hash, is_profile=False):
    kb = InlineKeyboardMarkup(row_width=2)
    kb.row(InlineKeyboardButton("📋 Подробный разбор", callback_data=f"detail:{photo_hash}"))
    if not is_profile:
        kb.row(
            InlineKeyboardButton("📈 План роста (PRO)", callback_data=f"growth:{photo_hash}"),
            InlineKeyboardButton("📤 Карточка для друга", callback_data=f"share:{photo_hash}"),
        )
    kb.row(
        InlineKeyboardButton("⚔️ Баттл 1 на 1", callback_data="menu:battle"),
        InlineKeyboardButton("🏠 Меню", callback_data="menu:home"),
    )
    return kb


def build_no_scans_kb(user_id):
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("💎 Купить сканы / PRO", callback_data="menu:buy"))
    kb.add(InlineKeyboardButton("🤝 Получить PRO за друзей", callback_data="menu:ref"))
    if is_channel_bonus_enabled() and not is_channel_bonus_claimed(user_id):
        kb.add(
            InlineKeyboardButton(
                f"📢 +{CHANNEL_SUB_BONUS} скан за подписку на канал",
                callback_data="menu:channel_bonus",
            )
        )
    kb.add(InlineKeyboardButton("🎁 Ввести промокод", callback_data="menu:promo"))
    return kb


# ==============================================================================
# ЯДРО АНАЛИЗА И ОЧЕРЕДЬ СКАНОВ
# ==============================================================================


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


def run_front_analysis_core(processed_bytes, gender="m", source_file_id=""):
    g = normalize_gender(gender)
    photo_hash = make_photo_hash(processed_bytes, gender=g, is_profile=False)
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
    geom_block = format_geometry_for_prompt(geom) if geom else ""
    prompt = build_adult_prompt(geom_block, gender=g)

    raw_resp, err = call_gemini_vision(processed_bytes, prompt, temperature=0.0, max_tokens=2200)
    if err or not raw_resp:
        return {"ok": False, "error": err or "Сервер анализа временно перегружен."}

    if "===SPLIT===" in raw_resp:
        part1, part2 = raw_resp.split("===SPLIT===", 1)
    else:
        part1, part2 = raw_resp, ""

    if not geom:
        geom = extract_visual_geometry(part1, gender=g)

    scores_text, final_score, category, verdict, params = normalize_adult_scores(
        part1, full_text=part2, geom=geom, gender=g
    )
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
    )
    metrics_json = serialize_metrics(
        gender=g,
        final_score=final_score,
        category=category,
        verdict=verdict,
        params_dict=params,
        symmetry_pct=(geom or {}).get("symmetry_pct"),
        face_shape=(geom or {}).get("face_shape", ""),
    )
    cache_put(
        photo_hash,
        scores_text,
        full_text,
        card_image=card_bytes,
        card_file_id="",
        metrics_json=metrics_json,
        source_file_id=source_file_id,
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


def run_profile_analysis_core(processed_bytes, gender="m"):
    g = normalize_gender(gender)
    photo_hash = make_photo_hash(processed_bytes, gender=g, is_profile=True)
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
                "На фото не виден боковой профиль (поворот 70–90°). "
                "Пришли чёткое фото строго сбоку — скан возвращён на баланс."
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
            safe_edit_text(
                f"⚠️ {html.escape(res['error'])}\n<i>Скан возвращён на баланс.</i>",
                chat_id,
                status_id,
                parse_mode="HTML",
            )
            return

        metrics = res.get("metrics") or {}
        score = metrics.get("final_score")
        cat = metrics.get("category") or (category_by_score(score, gender=gender) if score else "")
        delta = record_user_scan_stats(uid, score=score, scan_increment=1)
        notify_referrer_on_first_scan(uid)

        delta_txt = ""
        if delta is not None and abs(delta) >= 0.1:
            sign = "+" if delta > 0 else ""
            delta_txt = f" ({sign}{delta:.1f} к прошлому)"

        g_badge = "👩 Женская" if gender == "f" else "👨 Мужская"
        caption = (
            f"<b>ADONIS PSL • {g_badge} шкала</b>\n"
            f"Итог: <b>{score:.1f}/8 — {html.escape(cat)}</b>{delta_txt}"
            if score is not None
            else "<b>ADONIS PSL • Готовый отчёт</b>"
        )
        kb = build_post_scan_kb(res["photo_hash"], is_profile=False)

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
                    category=cat,
                    verdict=metrics.get("verdict"),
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

        safe_delete_message(chat_id, status_id)
    except Exception as e:
        log_error(f"_process_front_task({uid}): {e}")
        _refund_task(task)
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
        res = run_profile_analysis_core(proc_bytes, gender=gender)
        if not res["ok"]:
            _refund_task(task)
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
            f"Итог профиля: <b>{score:.1f}/8 — {html.escape(cat)}</b>"
            if score is not None
            else "<b>📐 Анализ бокового профиля PRO</b>"
        )
        kb = build_post_scan_kb(res["photo_hash"], is_profile=True)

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

        safe_delete_message(chat_id, status_id)
    except Exception as e:
        log_error(f"_process_profile_task({uid}): {e}")
        _refund_task(task)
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
            f"Боец 1: <b>{battle_data['score1']:.1f}/8</b> ({html.escape(battle_data['cat1'])})\n"
            f"Боец 2: <b>{battle_data['score2']:.1f}/8</b> ({html.escape(battle_data['cat2'])})\n"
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

        safe_delete_message(chat_id, status_id)
    except Exception as e:
        log_error(f"_process_battle_task({uid}): {e}")
        _refund_task(task)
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
            "Лимит обновится завтра в 00:00 — или докупи пакет сканов в /buy.",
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
        safe_send_message(
            chat_id,
            "✅ <b>Фото №1 получено!</b> Теперь отправь <b>фото №2</b> (анфас).",
            parse_mode="HTML",
        )


# ==============================================================================
# ОПЛАТА (STARS + CRYPTOBOT)
# ==============================================================================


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
            f"💰 <b>Оплата CryptoBot #{invoice_id}</b>\n"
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
        f"🤖 <b>Счёт CryptoBot #{inv['invoice_id']} создан</b>\n\n"
        f"Тариф: <b>{html.escape(plan['title'])}</b>\n"
        f"К оплате: <b>{rub_amount} ₽</b> (в USDT / TON / BTC по курсу)\n"
        + (f"Промокод: <code>{html.escape(promo)}</code> (-{pr['discount_pct']}%)\n" if promo else "")
        + "Счёт действует 30 минут. После оплаты доступ откроется автоматически (или нажми «Проверить оплату»).",
        parse_mode="HTML",
        reply_markup=kb,
    )


# ==============================================================================
# АДМИН И МОДЕРАТОР-ПАНЕЛЬ + КОМАНДЫ УПРАВЛЕНИЯ
# ==============================================================================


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
            InlineKeyboardButton("🛡 Модераторы", callback_data="staff:mods"),
            InlineKeyboardButton("🤖 Модели ИИ", callback_data="staff:models"),
        )
        kb.row(
            InlineKeyboardButton("📢 Рассылка", callback_data="staff:broadcast"),
            InlineKeyboardButton("💾 Бэкап БД", callback_data="staff:backup"),
        )
    kb.row(InlineKeyboardButton("⬅️ Главное меню", callback_data="menu:home"))
    return "\n".join(lines), kb


def build_stats_text():
    today = get_today_str()
    now = int(time.time())
    with db_conn() as conn:
        c = conn.cursor()
        total_users = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        banned_users = c.execute("SELECT COUNT(*) FROM users WHERE COALESCE(is_banned, 0) = 1").fetchone()[0]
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

    src_counts = {"ref": 0, "promo": 0, "admin": 0, "paid_week": 0, "paid_month": 0, "paid_6m": 0, "paid_life": 0, "paid_other": 0}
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

    mods_cnt = len(list_moderators_db())
    models_s = ", ".join(get_active_models())
    return (
        "<b>📊 Статистика Adonis PSL Bot</b>\n\n"
        f"👥 Пользователей: <b>{total_users}</b> (в бане: {banned_users})\n"
        f"🛡 Модераторов: <b>{mods_cnt}</b>\n"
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
            if src not in ("ref", "promo", "admin"):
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
        "pro7": "[нед.]",
        "pro30": "[мес.]",
        "pro180": "[6м]",
        "pro_life": "[∞купл.]",
        "ref": "[друзья]",
        "promo": "[промо]",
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
        "  <code>. добавить тариф pack30 30сканов 180 350 💥 30 сканов</code>\n"
        "  <code>. добавить тариф pro14 14д 220 400 ⚡ PRO 14 дней 12/д</code>\n"
        "  <code>. добавить тариф pro24h 24ч 60 120 🔥 PRO на сутки 10/д</code>\n"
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
        "• Бан / разбан обычных юзеров, выдача сканов и срочного PRO (до 30 дн.)\n"
        "• <i>Нет доступа к тарифам, промокодам, моделям, рассылкам, бэкапам и владельцу.</i>\n\n"
        "<b>Команды:</b>\n"
        "• <code>. добавить модератора @user</code> (или ID)\n"
        "• <code>. снять модератора @user</code> (или ID)"
    )
    kb = InlineKeyboardMarkup(row_width=1)
    kb.add(InlineKeyboardButton("⬅️ В админ-панель", callback_data="staff:home"))
    return "\n".join(lines), kb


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
        "• <code>. стата</code> — статистика бота\n"
        "• <code>. про [фильтр]</code> — список PRO (все / друзья / неделя / месяц / 6мес / навсегда / купленные / промо / админ)\n"
        "• <code>. инфо @user</code> — полная карточка пользователя\n"
        "• <code>. юзеры [страница]</code> — список пользователей\n"
        "• <code>. выдать @user 5</code> — выдать 5 сканов\n"
        "• <code>. выдать про @user 7д</code> (или <code>12ч</code>, <code>30м</code>, для админа: <code>навсегда</code>)\n"
        "• <code>. снять про @user</code> — снять PRO\n"
        "• <code>. бан @user</code> / <code>. разбан @user</code>\n"
    )
    if is_adm:
        txt += (
            "\n<b>Только для владельца:</b>\n"
            "• <code>. тарифы</code> — управление тарифами\n"
            "• <code>. добавить тариф id знач зв руб Название [лимит/д]</code>\n"
            "• <code>. цена id зв руб</code> / <code>. тариф вкл|выкл id</code> / <code>. удалить тариф id</code>\n"
            "• <code>. модераторы</code> / <code>. добавить модератора @user</code> / <code>. снять модератора @user</code>\n"
            "• <code>. промокоды</code> / <code>. создать промокод награда КОД [лимит] [срок]</code>\n"
            "• <code>. выдать промокод @user КОД</code> / <code>. удалить промокод КОД</code>\n"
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


def handle_dot_staff_command(message):
    uid = message.from_user.id
    chat_id = message.chat.id
    if not is_staff(uid):
        return False

    raw = (message.text or "").strip()
    if not raw.startswith("."):
        return False
    body = raw[1:].strip()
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
            + f"Сканов всего: <b>{scans}</b> | Лучший: <b>{best_s:.1f}</b> | Последний: <b>{last_s:.1f}</b>\n"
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

    if low.startswith("снять про "):
        tid = resolve_target_user(body[10:].strip())
        if not tid:
            safe_send_message(chat_id, "❌ Пользователь не найден.")
            return True
        if is_admin(tid) and not is_adm:
            safe_send_message(chat_id, "⛔️ Нельзя менять статус владельца.")
            return True
        with db_conn() as conn:
            conn.cursor().execute(
                "UPDATE users SET is_premium = 0, pro_tier = 0, pro_until = 0, pro_source = '', pro_daily_limit = 0 WHERE user_id = ?",
                (tid,),
            )
        safe_send_message(chat_id, f"✅ PRO снят у пользователя <code>{tid}</code>.", parse_mode="HTML")
        return True

    if low.startswith("выдать промокод "):
        if not is_adm:
            safe_send_message(chat_id, "⛔️ Эта команда доступна только владельцу.")
            return True
        parts = body.split()
        if len(parts) < 4:
            safe_send_message(chat_id, "Формат: <code>. выдать промокод @user КОД</code>", parse_mode="HTML")
            return True
        tid = resolve_target_user(parts[2])
        if not tid:
            safe_send_message(chat_id, "❌ Пользователь не найден.")
            return True
        code = parts[3].strip().upper()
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

    if low.startswith("выдать про "):
        parts = body.split()
        if len(parts) < 3:
            safe_send_message(
                chat_id,
                "Формат: <code>. выдать про @user 7д</code> (или <code>12ч</code>, <code>30м</code>, <code>навсегда</code>)",
                parse_mode="HTML",
            )
            return True
        tid = resolve_target_user(parts[2])
        if not tid:
            safe_send_message(chat_id, "❌ Пользователь не найден.")
            return True
        dur_tok = parts[3].lower() if len(parts) >= 4 else "30д"
        if dur_tok in ("навсегда", "life", "forever", "∞"):
            if not is_adm:
                safe_send_message(chat_id, "⛔️ Выдавать PRO Навсегда может только владелец.")
                return True
            ensure_user(tid)
            with db_conn() as conn:
                conn.cursor().execute(
                    "UPDATE users SET is_premium = 1, pro_tier = 2, pro_until = 0, pro_source = 'admin', pro_daily_limit = 0 WHERE user_id = ?",
                    (tid,),
                )
            safe_send_message(tid, "💎 Администратор выдал тебе <b>PRO Навсегда</b>!", parse_mode="HTML")
            safe_send_message(chat_id, f"✅ Выдан <b>PRO Навсегда</b> пользователю <code>{tid}</code>.", parse_mode="HTML")
            return True

        dur_sec = parse_promo_duration_token(dur_tok)
        if dur_sec is None and dur_tok.isdigit():
            dur_sec = int(dur_tok) * 86400
        if not dur_sec:
            safe_send_message(chat_id, "⚠️ Неверный срок. Пример: <code>30м</code>, <code>12ч</code>, <code>7д</code>, <code>1мес</code>.", parse_mode="HTML")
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

    if low.startswith("выдать "):
        parts = body.split()
        if len(parts) < 3 or not parts[2].isdigit():
            safe_send_message(chat_id, "Формат: <code>. выдать @user 5</code>", parse_mode="HTML")
            return True
        tid = resolve_target_user(parts[1])
        if not tid:
            safe_send_message(chat_id, "❌ Пользователь не найден.")
            return True
        amt = int(parts[2])
        if not is_adm and amt > 100:
            safe_send_message(chat_id, "⛔️ Модератор может выдать максимум 100 сканов за раз.")
            return True
        ensure_user(tid)
        with db_conn() as conn:
            conn.cursor().execute("UPDATE users SET free_limit = free_limit + ? WHERE user_id = ?", (amt, tid))
        safe_send_message(tid, f"⚡ На твой баланс начислено <b>+{amt} сканов</b>!", parse_mode="HTML")
        safe_send_message(chat_id, f"✅ Начислено <b>+{amt} сканов</b> пользователю <code>{tid}</code>.", parse_mode="HTML")
        return True

    # ---------------- КОМАНДЫ ТОЛЬКО ДЛЯ ВЛАДЕЛЬЦА ----------------
    if not is_adm:
        safe_send_message(chat_id, "⛔️ Эта команда доступна только владельцу бота.")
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
        # . добавить тариф id значение зв руб Название [лимит/д]
        parts = body.split()
        if len(parts) < 7:
            safe_send_message(
                chat_id,
                "Формат:\n<code>. добавить тариф id значение зв руб Название [лимит/д]</code>\n"
                "Пример:\n<code>. добавить тариф pro14 14д 220 400 ⚡ PRO 14 дней 12/д</code>",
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
            safe_send_message(chat_id, "Формат: <code>. цена pack5 50 100</code>", parse_mode="HTML")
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
        tid = resolve_target_user(body[20:].strip())
        if not tid:
            safe_send_message(chat_id, "❌ Пользователь не найден (он должен хотя бы раз нажать /start).")
            return True
        if is_admin(tid):
            safe_send_message(chat_id, "ℹ️ Этот пользователь уже является владельцем.")
            return True
        add_moderator_db(tid, added_by=uid)
        safe_send_message(tid, "🛡 Тебе выданы права <b>Модератора</b>! Используй кнопку панели в /start или <code>. помощь</code>.", parse_mode="HTML")
        safe_send_message(chat_id, f"✅ Пользователь <code>{tid}</code> назначен модератором.", parse_mode="HTML")
        return True

    if low.startswith("снять модератора "):
        tid = resolve_target_user(body[17:].strip())
        if not tid:
            safe_send_message(chat_id, "❌ Пользователь не найден.")
            return True
        removed = remove_moderator_db(tid)
        if removed:
            safe_send_message(tid, "ℹ️ Твои права модератора сняты.")
            safe_send_message(chat_id, f"✅ Модератор <code>{tid}</code> снят.", parse_mode="HTML")
        else:
            safe_send_message(chat_id, "ℹ️ Этот пользователь не был модератором.")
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


# ==============================================================================
# ОБРАБОТЧИКИ КОМАНД, КНОПОК, ПЛАТЕЖЕЙ И ФОТО
# ==============================================================================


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
    t, kb = build_buy_screen(uid)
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
    safe_send_message(
        message.chat.id,
        f"<b>⚔️ Баттл 1 на 1</b> (стоимость: {BATTLE_SCAN_COST} скана)\n\n"
        "Выбери шкалу оценивания для обоих бойцов:",
        parse_mode="HTML",
        reply_markup=build_gender_pick_kb("battle", g),
    )


@bot.message_handler(commands=["admin", "panel", "stats", "pro", "plans", "mods", "promos", "backup", "restore"])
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
        report_ctx = f"{scores_t}\n\n{full_t}"[:3500]
        prompt = get_growth_plan_prompt(gender).format(report_context=report_ctx)
        raw, err = call_gemini_text(prompt, temperature=0.35, max_tokens=1800)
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
    msg_id = call.message.message_id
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
        send_main_menu(chat_id, uid, edit_msg_id=msg_id)
        return

    if data == "menu:home":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        send_main_menu(chat_id, uid, edit_msg_id=msg_id)
        return

    if data == "menu:front":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        g = get_user_gender(uid)
        safe_edit_text(
            "<b>📸 Анализ лица анфас (500 точек)</b>\n\nВыбери шкалу оценивания:",
            chat_id,
            msg_id,
            parse_mode="HTML",
            reply_markup=build_gender_pick_kb("front", g),
        )
        return

    if data == "menu:profile_scan":
        clear_pending_modes(uid)
        _, pro_tier, _, _ = get_user_access(uid)
        if pro_tier <= 0 and not is_staff(uid):
            safe_answer_cb(call.id, "Анализ бокового профиля доступен только с подпиской PRO!", show_alert=True)
            t, kb = build_buy_screen(uid)
            safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return
        safe_answer_cb(call.id)
        g = get_user_gender(uid)
        safe_edit_text(
            "<b>📐 Анализ бокового профиля (PRO)</b>\n\nВыбери шкалу оценивания:",
            chat_id,
            msg_id,
            parse_mode="HTML",
            reply_markup=build_gender_pick_kb("profile", g),
        )
        return

    if data == "menu:battle":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        g = get_user_gender(uid)
        safe_edit_text(
            f"<b>⚔️ Баттл 1 на 1</b> (стоимость: {BATTLE_SCAN_COST} скана)\n\n"
            "Выбери шкалу оценивания для обоих бойцов:",
            chat_id,
            msg_id,
            parse_mode="HTML",
            reply_markup=build_gender_pick_kb("battle", g),
        )
        return

    if data.startswith("pickg:"):
        parts = data.split(":")
        if len(parts) == 3:
            mode, g = parts[1], normalize_gender(parts[2])
            set_user_gender(uid, g)
            g_lbl = "👩 Женская" if g == "f" else "👨 Мужская"
            safe_answer_cb(call.id, f"Выбрана {g_lbl} шкала")
            kb = InlineKeyboardMarkup()
            kb.add(InlineKeyboardButton("⬅️ Главное меню", callback_data="menu:home"))
            if mode == "front":
                clear_pending_modes(uid)
                safe_edit_text(
                    f"<b>📸 Анализ анфас • {g_lbl} шкала</b>\n\n"
                    "Отправь чёткое фото лица анфас (ровный свет, камера на уровне глаз, без очков и фильтров).",
                    chat_id,
                    msg_id,
                    parse_mode="HTML",
                    reply_markup=kb,
                )
            elif mode == "profile":
                set_awaiting_profile(uid, gender=g)
                safe_edit_text(
                    f"<b>📐 Боковой профиль PRO • {g_lbl} шкала</b>\n\n"
                    "Отправь чёткое фото строго <b>сбоку (90°)</b>, чтобы были видны подбородок, нос и линия челюсти.",
                    chat_id,
                    msg_id,
                    parse_mode="HTML",
                    reply_markup=kb,
                )
            elif mode == "battle":
                set_awaiting_battle(uid, gender=g, msg1=None)
                safe_edit_text(
                    f"<b>⚔️ Баттл 1 на 1 • {g_lbl} шкала</b>\n\n"
                    f"Отправь <b>2 фото анфас</b> (по очереди или сразу альбомом).\n"
                    f"Стоимость: <b>{BATTLE_SCAN_COST} скана</b> (при ошибке возвращаются).",
                    chat_id,
                    msg_id,
                    parse_mode="HTML",
                    reply_markup=kb,
                )
        return

    if data.startswith("setg:"):
        g = normalize_gender(data.split(":", 1)[1])
        set_user_gender(uid, g)
        safe_answer_cb(call.id, "Шкала переключена!")
        t, kb = build_me_screen(uid)
        safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
        return

    if data == "menu:buy":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        t, kb = build_buy_screen(uid)
        safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
        return

    if data == "menu:ref":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        t, kb = build_ref_screen(uid)
        safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
        return

    if data == "menu:me":
        clear_pending_modes(uid)
        safe_answer_cb(call.id)
        t, kb = build_me_screen(uid)
        safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
        return

    if data == "menu:scale":
        safe_answer_cb(call.id)
        t, kb = build_scale_screen(get_user_gender(uid))
        safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
        return

    if data.startswith("scale:"):
        g = normalize_gender(data.split(":", 1)[1])
        safe_answer_cb(call.id)
        t, kb = build_scale_screen(g)
        safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
        return

    if data == "menu:promo":
        clear_pending_modes(uid)
        set_awaiting_promo(uid)
        safe_answer_cb(call.id)
        kb = InlineKeyboardMarkup()
        kb.add(InlineKeyboardButton("❌ Отмена", callback_data="menu:home"))
        safe_edit_text(
            "<b>🎁 Ввод промокода</b>\n\nОтправь свой промокод текстовым сообщением:",
            chat_id,
            msg_id,
            parse_mode="HTML",
            reply_markup=kb,
        )
        return

    if data == "menu:channel_bonus":
        safe_answer_cb(call.id)
        if not is_channel_bonus_enabled():
            return
        if is_channel_bonus_claimed(uid):
            safe_send_message(chat_id, "✅ Ты уже получил бонус за подписку на канал.")
            return
        kb = InlineKeyboardMarkup(row_width=1)
        kb.add(InlineKeyboardButton("📢 Подписаться на канал", url=get_channel_url()))
        kb.add(InlineKeyboardButton("✅ Проверить подписку", callback_data="channel:check"))
        kb.add(InlineKeyboardButton("⬅️ Назад", callback_data="menu:home"))
        safe_edit_text(
            f"<b>📢 Бонус +{CHANNEL_SUB_BONUS} бесплатный скан</b>\n\n"
            "1. Подпишись на наш канал по кнопке ниже\n"
            "2. Нажми «Проверить подписку» — скан зачислится мгновенно!",
            chat_id,
            msg_id,
            parse_mode="HTML",
            reply_markup=kb,
        )
        return

    if data == "channel:check":
        if not is_channel_bonus_enabled():
            safe_answer_cb(call.id)
            return
        if is_channel_bonus_claimed(uid):
            safe_answer_cb(call.id, "Бонус уже получен!", show_alert=True)
            return
        try:
            member = bot.get_chat_member(get_channel_chat_id(), uid)
            if member.status in ("member", "administrator", "creator"):
                if claim_channel_bonus(uid):
                    safe_answer_cb(call.id, f"+{CHANNEL_SUB_BONUS} скан начислен!", show_alert=True)
                    send_main_menu(chat_id, uid, edit_msg_id=msg_id)
                else:
                    safe_answer_cb(call.id, "Бонус уже был получен.", show_alert=True)
            else:
                safe_answer_cb(call.id, "Подписка не найдена. Подпишись и нажми ещё раз!", show_alert=True)
        except Exception as e:
            log_error(f"channel:check({uid}): {e}")
            safe_answer_cb(call.id, "Не удалось проверить подписку. Попробуй через пару секунд.", show_alert=True)
        return

    if data.startswith("buy:plan:"):
        pid = data.split(":", 2)[2]
        plan = get_plan_any(pid)
        if not plan:
            safe_answer_cb(call.id, "Тариф больше не доступен.", show_alert=True)
            return
        pr = get_plan_pricing(pid, user_id=uid)
        safe_answer_cb(call.id)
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
        if sup_url:
            kb.add(InlineKeyboardButton("💬 Оплата картой / Поддержка", url=sup_url))
        kb.add(InlineKeyboardButton("⬅️ К тарифам", callback_data="menu:buy"))

        promo_note = (
            f"\n🎁 Скидка <b>-{pr['discount_pct']}%</b> (<code>{html.escape(pr['promo_code'])}</code>)"
            if pr["promo_code"]
            else ""
        )
        safe_edit_text(
            f"<b>{html.escape(plan['title'])}</b>\n\n"
            f"{html.escape(plan.get('desc') or '')}{promo_note}\n\n"
            f"Цена: <b>{pr['stars']} ⭐</b> или <b>{pr['rub']} ₽</b>\n"
            "Выбери удобный способ оплаты:",
            chat_id,
            msg_id,
            parse_mode="HTML",
            reply_markup=kb,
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
            lines.append(f"• #{inv_id} — <b>{html.escape(t_name)}</b> ({rub_amt} ₽, осталось {format_time_left(exp_at)})")
            kb.add(InlineKeyboardButton(f"🔄 Проверить #{inv_id}", callback_data=f"crypto:check:{inv_id}"))
        kb.add(InlineKeyboardButton("⬅️ К тарифам", callback_data="menu:buy"))
        safe_edit_text("\n".join(lines), chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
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
                safe_edit_text("❌ Счёт отменён.", chat_id, msg_id)
                return
        safe_answer_cb(call.id)
        return

    if data.startswith("detail:"):
        ph = data.split(":", 1)[1]
        if not is_valid_photo_hash(ph):
            safe_answer_cb(call.id, "Некорректный отчёт.")
            return
        cached = cache_get(ph)
        if not cached:
            safe_answer_cb(call.id, "Отчёт устарел в кэше.", show_alert=True)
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
            safe_answer_cb(call.id)
            return
        _, pro_tier, _, _ = get_user_access(uid)
        if pro_tier <= 0 and not is_staff(uid):
            safe_answer_cb(call.id, "Персональный план роста доступен только в PRO!", show_alert=True)
            t, kb = build_buy_screen(uid)
            safe_send_message(chat_id, t, parse_mode="HTML", reply_markup=kb)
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
            safe_answer_cb(call.id)
            return
        with _share_busy_lock:
            if (uid, ph) in _share_busy:
                safe_answer_cb(call.id, "Карточка уже создаётся...")
                return
            _share_busy.add((uid, ph))
        safe_answer_cb(call.id, "Рисую карточку для сторис...")
        threading.Thread(target=_run_share_card_async, args=(chat_id, uid, ph), daemon=True).start()
        return

    # ---------------- STAFF CALLBACKS ----------------
    if data.startswith("staff:") or data.startswith("model:") or data.startswith("bcast:"):
        if not is_staff(uid):
            safe_answer_cb(call.id, "Нет прав.", show_alert=True)
            return

        if data == "staff:home":
            clear_pending_modes(uid)
            safe_answer_cb(call.id)
            t, kb = build_staff_panel(uid)
            safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return

        if data == "staff:stats":
            safe_answer_cb(call.id)
            kb = InlineKeyboardMarkup()
            kb.add(InlineKeyboardButton("🔄 Обновить", callback_data="staff:stats"))
            kb.add(InlineKeyboardButton("⬅️ В панель", callback_data="staff:home"))
            safe_edit_text(build_stats_text(), chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return

        if data == "staff:help":
            safe_answer_cb(call.id)
            kb = InlineKeyboardMarkup()
            kb.add(InlineKeyboardButton("⬅️ В панель", callback_data="staff:home"))
            safe_edit_text(build_staff_help_text(uid), chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return

        if data.startswith("staff:pro:"):
            flt = data.split(":", 2)[2]
            safe_answer_cb(call.id)
            t, kb = build_pro_list_screen(flt)
            safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return

        if data.startswith("staff:users:"):
            pg_s = data.split(":", 2)[2]
            pg = int(pg_s) if pg_s.isdigit() else 1
            safe_answer_cb(call.id)
            t, kb = build_users_page_screen(pg)
            safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return

        if not is_admin(uid):
            safe_answer_cb(call.id, "Доступно только владельцу.", show_alert=True)
            return

        if data == "staff:plans":
            safe_answer_cb(call.id)
            t, kb = build_plans_admin_screen()
            safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return

        if data == "staff:promos":
            safe_answer_cb(call.id)
            t, kb = build_promos_admin_screen()
            safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return

        if data == "staff:mods":
            safe_answer_cb(call.id)
            t, kb = build_mods_admin_screen()
            safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return

        if data == "staff:models":
            safe_answer_cb(call.id)
            set_awaiting_model(uid)
            kb = InlineKeyboardMarkup(row_width=1)
            for m in PRESET_MODELS:
                kb.add(InlineKeyboardButton(f"🤖 {m}", callback_data=f"model:set:{m}"))
            kb.add(InlineKeyboardButton("⬅️ В панель", callback_data="staff:home"))
            safe_edit_text(
                f"<b>🤖 Модели ИИ</b>\nАктивные: <code>{html.escape(', '.join(get_active_models()))}</code>\n\n"
                "Нажми на пресет или отправь список моделей текстом:",
                chat_id,
                msg_id,
                parse_mode="HTML",
                reply_markup=kb,
            )
            return

        if data.startswith("model:set:"):
            m_name = data.split(":", 2)[2]
            saved = set_active_models([m_name])
            clear_awaiting_model(uid)
            safe_answer_cb(call.id, f"Выбрана модель {m_name}")
            t, kb = build_staff_panel(uid)
            safe_edit_text(
                f"✅ Активная модель: <code>{html.escape(', '.join(saved))}</code>\n\n{t}",
                chat_id,
                msg_id,
                parse_mode="HTML",
                reply_markup=kb,
            )
            return

        if data == "staff:backup":
            safe_answer_cb(call.id, "Создаю бэкап...")
            send_db_backup_to_chat(chat_id)
            return

        if data == "staff:broadcast":
            clear_pending_modes(uid)
            with _broadcast_lock:
                _broadcast_state[uid] = {"step": "await_content"}
            safe_answer_cb(call.id)
            kb = InlineKeyboardMarkup()
            kb.add(InlineKeyboardButton("❌ Отмена", callback_data="bcast:cancel"))
            safe_edit_text(
                "📢 <b>Режим рассылки</b>\nПришли сообщение (текст, фото или пост) — я покажу предпросмотр перед отправкой.",
                chat_id,
                msg_id,
                parse_mode="HTML",
                reply_markup=kb,
            )
            return

        if data == "bcast:cancel":
            clear_broadcast_state(uid)
            safe_answer_cb(call.id, "Рассылка отменена.")
            t, kb = build_staff_panel(uid)
            safe_edit_text(t, chat_id, msg_id, parse_mode="HTML", reply_markup=kb)
            return

        if data == "bcast:confirm":
            with _broadcast_lock:
                st = _broadcast_state.pop(uid, None)
            if not st or st.get("step") != "confirm":
                safe_answer_cb(call.id, "Сессия рассылки истекла.")
                return
            safe_answer_cb(call.id, "Рассылка запущена!")
            safe_edit_text("🚀 Рассылка запущена в фоне. По завершении придёт отчёт.", chat_id, msg_id)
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

    # 1. Рассылка админа с медиа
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

    # 2. Восстановление БД админом (.db файл)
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

    # 3. Режим Баттл 1 на 1 (поддержка альбомов и отправки по одному)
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
            safe_send_message(
                chat_id,
                "✅ <b>Фото №1 получено!</b> Теперь отправь <b>фото №2</b> (анфас).",
                parse_mode="HTML",
            )
            return
        else:
            pop_awaiting_battle(uid)
            start_battle_job(chat_id, uid, battle_item["msg1"], file_id, battle_item["gender"])
            return

    # 4. Режим Бокового профиля (PRO)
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
    mode_lbl = "📐 Анализирую боковой профиль PRO..." if is_prof else "🧬 Сканирую 500 точек, симметрию и кожу..."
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

    text = (message.text or "").strip()
    if not text:
        return

    # 1. Админская рассылка текстом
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

    # 2. Смена модели ИИ текстом
    if is_admin(uid) and is_awaiting_model(uid) and not text.startswith("."):
        clear_awaiting_model(uid)
        parsed = parse_models_input(text)
        if not parsed:
            safe_send_message(chat_id, "⚠️ Некорректное имя модели. Отмена.")
            return
        saved = set_active_models(parsed)
        safe_send_message(chat_id, f"✅ Активные модели обновлены: <code>{html.escape(', '.join(saved))}</code>", parse_mode="HTML")
        return

    # 3. Команды стаффа через точку (`. стата`, `. тарифы`, ...)
    if is_staff(uid) and text.startswith("."):
        if handle_dot_staff_command(message):
            return

    # 4. Ввод промокода
    if is_awaiting_promo(uid):
        clear_awaiting_promo(uid)
        _, _, res_msg = activate_promocode_for_user(uid, text)
        safe_send_message(chat_id, res_msg, parse_mode="HTML", reply_markup=build_main_menu_kb(uid))
        return

    # 5. Обычный текст -> подсказка + главное меню
    safe_send_message(
        chat_id,
        "📸 Отправь <b>фото лица анфас</b> для анализа или выбери нужный раздел в меню:",
        parse_mode="HTML",
        reply_markup=build_main_menu_kb(uid),
    )


# ==============================================================================
# СЕРВИСНЫЕ ПОТОКИ И ЗАПУСК БОТА
# ==============================================================================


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
                BotCommand("scale", "Шкала PSL (1.0–8.0)"),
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


def main():
    print(f"[BOOT] DB_PATH = {DB_PATH}")
    init_db()
    ensure_user_columns()
    load_active_models_from_db()
    load_plans_from_db()
    load_moderators_from_db()
    is_mediapipe_available()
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