import hmac
import re
import secrets
import time
from functools import wraps
from flask import Blueprint, abort, jsonify, render_template, request, redirect, url_for, session, flash, current_app
from app import supabase, supabase_admin
from app import limiter as _limiter
from flask_limiter.util import get_remote_address

LOGIN_PER_ACCOUNT = "10 per minute"        # wrong passwords for one account
LOGIN_PER_ADDRESS = "100 per minute"       # one classroom behind one address
LOGIN_PAGE_PER_ADDRESS = "1000 per hour"   # opening the sign-in page (default is 200/h)
from app.models.user_model import get_user_by_id
from app.services.security_service import csrf_protect_form
from app.services.session_lifetime import LIFETIME_KEY, login_lifetime_seconds

auth_bp = Blueprint("auth", __name__)


# ============================================================
# DECORATORS — ใช้ครอบ route เพื่อเช็คสิทธิ์
# ============================================================

def login_required(f):
    """ต้อง login ก่อนถึงจะเข้าหน้านี้ได้"""
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("กรุณาเข้าสู่ระบบก่อน", "warning")
            return redirect(url_for("auth.login"))
        return f(*args, **kwargs)
    return decorated


def role_required(*roles):
    """เช็คว่า role ตรงกับที่กำหนดหรือไม่ เช่น @role_required('admin', 'teacher')"""
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if "user_role" not in session or session["user_role"] not in roles:
                flash("คุณไม่มีสิทธิ์เข้าถึงหน้านี้", "danger")
                return redirect(url_for("auth.login"))
            return f(*args, **kwargs)
        return decorated
    return decorator


# A login lasts up to 120 days (admin: 10 years), and is_active was only read at
# login, so an account the admin closed kept working. Every ACTIVE_RECHECK_S the
# account is read again (one query); closed, deleted or with another role: logged out.
ACTIVE_RECHECK_S = 300
ACTIVE_CHECKED_KEY = "_active_checked_at"

# Accounts the admin deleted or retired while this server process runs (2026-12-09):
# their open logins end on the next request instead of up to ACTIVE_RECHECK_S later
# (a deleted student kept the app for minutes and its account page crashed). Memory
# only, one process: after a restart the timed re-check above is the backstop.
_REVOKED: set[str] = set()


def revoke_sessions(user_id) -> None:
    """End every open login of this account at its next request."""
    _REVOKED.add(str(user_id))


def unrevoke_sessions(user_id) -> None:
    """The account may log in again (restored by the admin, or signed in after a check)."""
    _REVOKED.discard(str(user_id))


@auth_bp.before_app_request
def recheck_account():
    if "user_id" not in session or request.endpoint in (None, "static", "health", "auth.logout", "auth.login"):
        return None
    if str(session["user_id"]) not in _REVOKED:
        now = time.time()
        checked = session.get(ACTIVE_CHECKED_KEY)
        if checked is None:
            # Logins from before this check: start the clock, ask at the next interval.
            session[ACTIVE_CHECKED_KEY] = now
            return None
        if now - checked < ACTIVE_RECHECK_S:
            return None
        try:
            res = (supabase_admin.table("users").select("is_active, role")
                   .eq("id", session["user_id"]).maybe_single().execute())
        except Exception:
            return None   # database unreachable: cannot tell, so ask again on the next request
        user = res.data if res else None
        if user and user.get("is_active") and user.get("role") == session.get("user_role"):
            session[ACTIVE_CHECKED_KEY] = now
            return None
    return end_session()


def end_session():
    """Log out an account that is closed, deleted or changed role: JSON 401 for API
    calls, otherwise back to the sign-in page with a notice."""
    session.clear()
    message = "บัญชีถูกปิดการใช้งานหรือสิทธิ์เปลี่ยน กรุณาเข้าสู่ระบบใหม่"
    if request.method != "GET" or request.is_json or "/api/" in request.path or request.path.endswith(".json"):
        return jsonify(ok=False, status="error", error=message, message=message), 401
    flash(message, "warning")
    return redirect(url_for("auth.login"))


def _regenerate_session():
    """Give the login a fresh session id (session fixation).

    Flask-Session's regenerate() deletes the old row from flask_sessions and
    picks a new sid, but skips an empty session. An empty one has no stored row,
    yet its cookie sid must not become the logged-in id either, so it gets a new
    sid directly.
    """
    interface = current_app.session_interface
    if session and hasattr(interface, "regenerate"):
        interface.regenerate(session)
    elif hasattr(session, "sid"):
        session.sid = secrets.token_hex(32)
    session.clear()


# ============================================================
# ROUTES
# ============================================================

@auth_bp.route("/")
def index():
    """หน้าแรก — redirect ตาม role"""
    if "user_id" not in session:
        return redirect(url_for("auth.login"))
    return _redirect_by_role(session.get("user_role"), app_start=True)


def _login_account_key():
    """Rate-limit key for a login attempt: the account being tried, normalised like login()."""
    return "login-account:" + _login_email(request.form.get("email", ""))


def _login_email(raw):
    email = (raw or "").strip()
    # Short IDs: 3-digit student IDs (001, 002, ...) and the test staff accounts;
    # Supabase still verifies passwords.
    if re.fullmatch(r"(?:\d{3}|t[1-5]|admin)", email, flags=re.IGNORECASE):
        email = f"{email.lower()}@smartcheck.local"
    elif re.fullmatch(r"\d{9}", email):
        # A nine-digit student ID (2026-12-01) signs in as that student's account email.
        # Unknown IDs fall through to an address that fails like a wrong password.
        email = _account_email("student_id", email, "student") or f"{email}@smartcheck.local"
    elif TEACHER_CODE.fullmatch(email):
        # A teacher code (2026-12-02): firstname.lastname, e.g. thanin.thongdee, any case.
        code = email.lower()
        email = _account_email("teacher_code", code, "teacher") or f"{code}@smartcheck.local"
    return email


# firstname.lastname (+ a number when the same full name is taken), any case.
TEACHER_CODE = re.compile(r"[A-Za-z]+\.[A-Za-z]+\d{0,2}")


def _account_email(column, value, role):
    """The account email of the user with this student ID or teacher code; None if none."""
    try:
        res = (supabase_admin.table("users").select("email").eq(column, value)
               .eq("role", role).limit(1).execute())
        rows = res.data or []
        return rows[0]["email"] if rows else None
    except Exception:
        return None


# A whole class signs in from one campus Wi-Fi address (NAT), so the per-address
# limits are sized for a room; password guessing is held back per account instead.
@auth_bp.route("/login", methods=["GET", "POST"])
@_limiter.limit(LOGIN_PER_ACCOUNT, methods=["POST"], key_func=_login_account_key)
@_limiter.limit(LOGIN_PER_ADDRESS, methods=["POST"], key_func=get_remote_address)
@_limiter.limit(LOGIN_PAGE_PER_ADDRESS, methods=["GET"], key_func=get_remote_address)
def login():
    if request.method == "GET":
        # Logged in already: the login form would render inside the app layout.
        if "user_id" in session:
            return _redirect_by_role(session.get("user_role"))
        return render_template("auth/login.html")

    email = _login_email(request.form.get("email", ""))
    password = request.form.get("password", "")

    try:
        # 1) Supabase Auth — sign in
        res = supabase.auth.sign_in_with_password({"email": email, "password": password})
        sb_user = res.user

        # 2) ดึง role จากตาราง users
        user = get_user_by_id(sb_user.id)
        if not user:
            flash("ไม่พบบัญชีในระบบ กรุณาติดต่อผู้ดูแล", "danger")
            return redirect(url_for("auth.login"))

        if not user.get("is_active"):
            flash("บัญชีถูกปิดการใช้งาน กรุณาติดต่อผู้ดูแล", "danger")
            return redirect(url_for("auth.login"))

        # 3) Session regeneration — ป้องกัน Session Fixation Attack
        # ต้องทำก่อน set ข้อมูล user ใด ๆ ลง session
        _regenerate_session()

        # 4) เก็บ session ใหม่หลัง regenerate แล้ว
        session["user_id"]      = str(sb_user.id)
        session["user_role"]    = user["role"]
        session["user_name"]    = user["full_name"]
        # Sprint 1C: per-session CSRF token (สร้างใหม่พร้อม session ใหม่)
        session["csrf_token"]   = secrets.token_hex(32)
        session[ACTIVE_CHECKED_KEY] = time.time()   # is_active was read just above
        unrevoke_sessions(sb_user.id)               # active now, so a past retirement no longer applies
        # Students in the app and admins stay logged in longer (session_lifetime.py).
        lifetime = login_lifetime_seconds(user["role"], from_app(), current_app.config)
        if lifetime:
            session[LIFETIME_KEY] = lifetime
        session.modified        = True

        # A6: force password change on first login after CSV import
        if user.get("must_change_password"):
            return redirect(url_for("auth.change_password"))

        return _redirect_by_role(user["role"], app_start=True)

    except Exception as e:
        flash("รหัสหรือรหัสผ่านไม่ถูกต้อง", "danger")
        return redirect(url_for("auth.login"))


@auth_bp.route("/change-password", methods=["GET", "POST"])
@login_required
@csrf_protect_form
def change_password():
    """เปลี่ยนรหัสผ่าน — ทั้งแบบบังคับ (first login หลัง CSV import) และแบบสมัครใจจาก sidebar"""
    if request.method == "GET":
        user = get_user_by_id(session["user_id"])
        forced = bool(user and user.get("must_change_password"))
        return render_template("auth/change_password.html", forced=forced)

    current_pw  = request.form.get("current_password", "")
    new_pw      = request.form.get("new_password", "")
    confirm_pw  = request.form.get("confirm_password", "")

    if len(new_pw) < 8:
        flash("รหัสผ่านต้องมีอย่างน้อย 8 ตัวอักษร", "danger")
        return render_template("auth/change_password.html", forced=False)

    if new_pw != confirm_pw:
        flash("รหัสผ่านทั้งสองช่องไม่ตรงกัน", "danger")
        return render_template("auth/change_password.html", forced=False)

    # Verify current password before allowing change — ป้องกัน CSRF account takeover
    user_id = session["user_id"]
    try:
        user = get_user_by_id(user_id)
        if not user or not user.get("email"):
            raise ValueError("user not found")
        supabase.auth.sign_in_with_password({
            "email":    user["email"],
            "password": current_pw,
        })
    except Exception:
        flash("ข้อมูลไม่ถูกต้อง", "danger")
        return render_template("auth/change_password.html", forced=False)

    try:
        # Update password via Supabase Auth admin API
        supabase_admin.auth.admin.update_user_by_id(user_id, {"password": new_pw})
        # Clear the force-change flag
        supabase_admin.table("users") \
            .update({"must_change_password": False}) \
            .eq("id", user_id).execute()
        flash("เปลี่ยนรหัสผ่านสำเร็จ — กรุณาเข้าสู่ระบบอีกครั้ง", "success")
        session.clear()
        return redirect(url_for("auth.login"))
    except Exception:
        flash("เปลี่ยนรหัสผ่านไม่สำเร็จ กรุณาลองใหม่", "danger")
        return render_template("auth/change_password.html", forced=False)


@auth_bp.route("/register")
def register():
    """ปิดการสมัครสมาชิกด้วยตัวเอง — Admin เป็นผู้สร้าง account ผ่าน CSV import เท่านั้น"""
    flash("การสมัครสมาชิกถูกปิด — กรุณาติดต่อผู้ดูแลระบบ", "warning")
    return redirect(url_for("auth.login"))


@auth_bp.route("/logout", methods=["GET", "POST"])
def logout():
    # Only a POST with the session's CSRF token logs out: a GET let any page
    # log users out (<img src=/logout>). A GET (old bookmark) just goes home.
    # No supabase.auth.sign_out(): that shared client holds whoever signed in
    # last, not this user; the app's login state is the Flask session.
    if request.method == "GET":
        return redirect(url_for("auth.index"))
    if "user_id" in session:   # already expired: nothing to protect, just clear
        token, expected = request.form.get("csrf_token", ""), session.get("csrf_token", "")
        if not expected or not hmac.compare_digest(token, expected):
            abort(403)
        from app.routes.push import forget_this_device   # push imports this module
        forget_this_device()
    session.clear()
    flash("ออกจากระบบแล้ว", "info")
    return redirect(url_for("auth.login"))


# ============================================================
# HELPERS
# ============================================================

# The Android app adds this to its User-Agent (android-app/build-apk.js appendUserAgent).
APP_USER_AGENT = "SmartCheckApp"


def from_app() -> bool:
    return APP_USER_AGENT in request.headers.get("User-Agent", "")


def _redirect_by_role(role: str, app_start: bool = False):
    """Redirect ไปหน้า dashboard ตาม role

    app_start: opening the app or logging in there. A student goes straight to
    the class open now (student.start_target) instead of the dashboard, in one
    redirect: each hop is a round trip through the tunnel (~0.3 s, 2026-11-02).
    """
    if role == "admin":
        return redirect(url_for("admin.dashboard"))
    elif role == "teacher":
        return redirect(url_for("teacher.dashboard"))
    elif app_start and from_app():
        from app.routes.student import start_target   # student imports this module
        return redirect(start_target())
    else:
        return redirect(url_for("student.dashboard"))
