import logging
import os
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from supabase import create_client, Client
from app.config import Config
from flask_session import Session
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

_log = logging.getLogger("smartcheck.app")

# Supabase clients (initialized in create_app)
supabase: Client = None          # ใช้ anon key — เรียกผ่าน RLS
supabase_admin: Client = None    # ใช้ service key — bypass RLS (สำหรับ admin operations)

# SQLAlchemy instance for Flask-Session (SQLAlchemy backend)
db = SQLAlchemy()


def get_rate_limit_key():
    """
    Per-user rate limiting for authenticated endpoints.
    ใช้ user_id ถ้า login แล้ว → นักศึกษาหลายคนบน WiFi เดียวกัน (NAT) ไม่กระทบกัน
    Fallback เป็น IP สำหรับ endpoint ที่ยังไม่ได้ login (เช่น login เอง)
    """
    try:
        from flask import session as _session
        uid = _session.get("user_id")
        if uid:
            return f"user:{uid}"
    except Exception:
        pass
    return f"ip:{get_remote_address()}"


def _limiter_storage_uri() -> str:
    """ใช้ Redis ถ้ามี REDIS_URL — มิฉะนั้น fallback เป็น in-memory (single-process only)"""
    from app.config import Config
    redis_url = getattr(Config, "REDIS_URL", "") or ""
    if redis_url:
        return redis_url
    _log.warning(
        "[SmartCheck] REDIS_URL not set — using in-memory rate limiter. "
        "Multi-worker deployments (gunicorn) will have per-process counters."
    )
    return "memory://"


# Rate limiter — created at module level so blueprints can import it before create_app().
# init_app(app) is called inside create_app() to bind it to the Flask instance.
limiter = Limiter(
    key_func=get_rate_limit_key,
    default_limits=["200 per hour"],
    storage_uri=_limiter_storage_uri(),
)


def _refresh_clients():
    """สร้าง supabase client ใหม่ (เรียกเมื่อ connection ตาย)"""
    global supabase, supabase_admin
    from app.services.supabase_http import harden
    supabase = harden(create_client(Config.SUPABASE_URL, Config.SUPABASE_ANON_KEY))
    supabase_admin = harden(create_client(Config.SUPABASE_URL, Config.SUPABASE_SERVICE_KEY))


def _trust_proxies(app):
    """Take the client address from X-Forwarded-For set by our own proxy.

    Without this, every request through cloudflared comes from 127.0.0.1, so
    per-IP rate limits (login: 10/min) are shared by all users.
    """
    hops = app.config.get("TRUSTED_PROXY_HOPS", 0)
    if hops:
        from werkzeug.middleware.proxy_fix import ProxyFix
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=hops, x_proto=hops)


def _cache_static_files(app):
    """Phones keep static files instead of re-asking on every page (8 requests on the
    check-in page, 2026-11-02). Each url_for('static') URL carries ?v=<file mtime>,
    so an edited file gets a new URL and still reaches them at once."""
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 7 * 24 * 3600

    @app.after_request
    def cache_versioned_static(response):
        from flask import request as freq
        if freq.path.startswith("/static/") and freq.args.get("v") and response.status_code in (200, 304):
            response.cache_control.max_age = 365 * 24 * 3600
            response.cache_control.public = True
            response.cache_control.immutable = True
        return response

    @app.url_defaults
    def static_version(endpoint, values):
        if endpoint == "static" and "filename" in values and "v" not in values:
            try:
                values["v"] = int(os.stat(os.path.join(app.static_folder, values["filename"])).st_mtime)
            except OSError:
                pass


def _retry_seconds():
    """Seconds until the limit that was hit resets (60 when it cannot be read)."""
    import time
    try:
        hit = limiter.current_limit
        if hit and hit.reset_at:
            return max(1, int(hit.reset_at - time.time()) + 1)
    except Exception:
        pass
    return 60


def page_not_found(e):
    """Thai 404 inside the app shell; API paths keep a JSON answer."""
    from flask import jsonify, render_template, request as freq
    if freq.is_json or "/api/" in freq.path:
        return jsonify({"status": "error", "message": "ไม่พบหน้าที่ต้องการ"}), 404
    return render_template("errors/not_found.html"), 404


def rate_limit_exceeded(e):
    from flask import jsonify, request as freq
    retry_after = getattr(e, "retry_after", None) or getattr(e, "description", None)
    # JSON response for API endpoints; plain redirect for page requests
    if freq.is_json or freq.path.startswith("/api/") or freq.path.startswith("/student/api/"):
        return jsonify({
            "status":      "error",
            "message":     "คำขอมากเกินไป กรุณารอสักครู่แล้วลองใหม่",
            "retry_after": str(retry_after) if retry_after else None,
        }), 429
    from flask import flash, redirect, render_template, session as fsession, url_for
    if fsession.get("user_id"):
        # Logged in: a redirect to the login form would show it inside the
        # app layout, and one to the dashboard can hit the same limit again.
        return render_template("errors/rate_limited.html", wait=_retry_seconds()), 429
    flash("คำขอมากเกินไป กรุณารอสักครู่แล้วลองใหม่", "warning")
    return redirect(url_for("auth.login"))


def connection_lost(e):
    """Supabase dropped the connection under a request (reads are already retried once
    in supabase_http).

    A page (GET) is tried once more; the second failure shows a retry page instead of
    redirecting again. Anything else gets a JSON 503: redirecting a POST re-sent it as
    a GET (405 on /api/checkin), and with Supabase down every answer redirected again.
    """
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
    from flask import Response, jsonify, redirect, request as freq
    _refresh_clients()
    message = "เชื่อมต่อฐานข้อมูลไม่ได้ชั่วคราว กรุณาลองใหม่อีกครั้ง"
    if freq.method != "GET" or freq.is_json or "/api/" in freq.path or freq.path.endswith(".json"):
        response = jsonify(ok=False, status="error", error=message, message=message)
        response.status_code = 503
        response.headers["Retry-After"] = "3"
        return response
    if freq.args.get("_retry"):
        return Response(
            '<!doctype html><html lang="th"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>เชื่อมต่อไม่ได้</title><body><h1>{message}</h1>'
            '<a href="">ลองใหม่</a></body></html>',
            status=503, mimetype="text/html", headers={"Cache-Control": "no-store", "Retry-After": "3"})
    parts = urlsplit(freq.url)
    query = urlencode(parse_qsl(parts.query, keep_blank_values=True) + [("_retry", "1")])
    return redirect(urlunsplit(parts._replace(query=query)))


def create_app():
    # Runs for both `python run.py` and gunicorn "app:create_app()".
    from app.runtime_check import check_face_runtime
    check_face_runtime()

    app = Flask(__name__)
    app.config.from_object(Config)
    if app.config["PERFORMANCE_LOG_ENABLED"]:
        from app.services.request_performance import init_request_performance
        init_request_performance(app)
    _trust_proxies(app)
    from app.services.esp32_totp import load_secret
    app.config["ESP32_TOTP_SECRET"] = load_secret()

    from app.services.proximity_receipt import load_secret as load_receipt_secret
    app.config["PROXIMITY_RECEIPT_SECRET"] = load_receipt_secret()

    # --- Structured logging (B10) ---
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    _log.setLevel(logging.INFO)
    _log.info("[SmartCheck] proximity method: %s", app.config["CHECKIN_PROXIMITY_METHOD"])
    if app.config.get("CHECKIN_TEST_REPEAT"):
        _log.warning("[SmartCheck] TEST MODE ON: CHECKIN_TEST_REPEAT=1 lets students check in "
                     "again to the same class. Remove it from .env after the test.")
    from app.services import face_engine
    face_engine.validate_config(app.config)   # fail fast: arcface without its thresholds
    _log.info("[SmartCheck] face engine: %s (model_version=%s)",
              face_engine.active_engine(app.config), face_engine.model_version(face_engine.active_engine(app.config)))
    if face_engine.active_engine(app.config) == "arcface" and app.config.get("FACE_ENGINE_WARMUP", True):
        face_engine.warm_up()
        from app.services.face_service import warm_up_antispoof
        try:
            warm_up_antispoof()
        except Exception as e:   # the check-in loads them itself; a cold first check-in only
            if face_engine.ort_device() == "cuda":
                raise   # FACE_ORT_DEVICE=cuda: a model that is not on the GPU stops the start
            _log.warning("[SmartCheck] anti-spoof warm-up failed: %s", type(e).__name__)
    if app.config.get("LINE_BEACON_ENABLED"):
        missing = [k for k in ("LINE_CHANNEL_SECRET", "LINE_CHANNEL_ACCESS_TOKEN", "PUBLIC_BASE_URL")
                   if not app.config.get(k)]
        if missing:
            raise RuntimeError("[SmartCheck] LINE_BEACON_ENABLED=1 needs " + ", ".join(missing))
        if not app.config["PUBLIC_BASE_URL"].startswith("https://"):
            raise RuntimeError("[SmartCheck] PUBLIC_BASE_URL must be an https URL (LINE opens it on phones)")
    _log.info("[SmartCheck] LINE Beacon proximity: %s", "on" if app.config.get("LINE_BEACON_ENABLED") else "off")
    # Suppress noisy third-party loggers
    logging.getLogger("apscheduler").setLevel(logging.WARNING)

    # --- SQLAlchemy (Flask-Session backend) ---
    app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv("DATABASE_URL")
    # Supabase closes idle connections (e.g. while the server PC sleeps); the next
    # request then failed with a 500 after login (iPad test, 2026-10-04). Check a
    # pooled connection before use and replace connections older than 5 minutes.
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"pool_pre_ping": True, "pool_recycle": 300}
    db.init_app(app)
    app.config["SESSION_SQLALCHEMY"] = db

    # --- Server-side sessions — Sprint 1A ---
    with app.app_context():
        db.create_all()
        Session(app)
    from app.services import session_lifetime
    session_lifetime.enable(app)

    # --- Rate limiter — Sprint 1C ---
    limiter.init_app(app)

    # --- Init Supabase ---
    _refresh_clients()

    # --- Register Blueprints ---
    from app.routes.auth import auth_bp
    from app.routes.admin import admin_bp
    from app.routes.teacher import teacher_bp
    from app.routes.student import student_bp
    from app.routes.api_checkin import api_checkin_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(admin_bp, url_prefix="/admin")
    app.register_blueprint(teacher_bp, url_prefix="/teacher")
    app.register_blueprint(student_bp, url_prefix="/student")
    app.register_blueprint(api_checkin_bp)
    from app.routes.line import line_bp
    app.register_blueprint(line_bp)
    from app.routes.push import push_bp
    app.register_blueprint(push_bp)
    from app.routes.scan_log import scan_log_bp
    app.register_blueprint(scan_log_bp)

    # --- Jinja2 filter: แปลง UTC → Thai time (UTC+7) ---
    from datetime import datetime, timedelta
    def to_thai_time(utc_str, fmt='%d/%m/%y %H:%M'):
        if not utc_str:
            return '—'
        try:
            s = str(utc_str).replace('Z', '+00:00')
            dt = datetime.fromisoformat(s)
            thai = dt + timedelta(hours=7)
            return thai.strftime(fmt)
        except Exception:
            return str(utc_str)[:16]
    app.jinja_env.filters['thai_time'] = to_thai_time
    # One date format on every screen: "6 พ.ย. 69" (owner decision 2026-11-07).
    from app.services.thai_dates import thai_date
    app.jinja_env.filters['thai_date'] = thai_date

    # --- Auto-reconnect เมื่อ httpx connection ตาย ---
    import httpx

    app.register_error_handler(httpx.RemoteProtocolError, connection_lost)
    app.register_error_handler(httpx.ReadTimeout, connection_lost)

    app.register_error_handler(429, rate_limit_exceeded)
    app.register_error_handler(404, page_not_found)

    _cache_static_files(app)

    # --- Security headers (A9) ---
    @app.after_request
    def add_security_headers(response):
        # Content-Security-Policy — adjust CDN allowlist as needed
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' cdn.jsdelivr.net "
                "'unsafe-inline' 'unsafe-eval'; "   # unsafe-eval required by MediaPipe WASM
            "style-src 'self' fonts.googleapis.com 'unsafe-inline'; "
            "font-src fonts.gstatic.com data:; "
            "img-src 'self' data: blob: https://*.supabase.co; "   # Supabase Storage signed URLs
            "media-src 'self' blob:; "
            "connect-src 'self' cdn.jsdelivr.net; "   # MediaPipe loads .binarypb/.data assets via fetch
            "frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"]         = "DENY"
        response.headers["Referrer-Policy"]          = "strict-origin-when-cross-origin"
        return response

    # --- Start Scheduler ---
    from app.scheduler import start_scheduler
    start_scheduler(app)

    # --- Health check ---
    @app.route("/health")
    def health():
        return "ok", 200

    return app
