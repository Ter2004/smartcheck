import logging
import json
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, jsonify, current_app, g, Response
from app.services.request_performance import execute_status_query
from app.routes.auth import login_required, role_required
from app import supabase_admin
from app.services.security_service import (
    csrf_protect,
    compute_embedding_integrity_hash,
)
from app.services.face_service import (
    DUPLICATE_THRESHOLD,
    DUPLICATE_GRAY_ZONE,
    CONTINUITY_THRESHOLD,
    cosine_similarity,
)
from app import limiter as _limiter

student_bp = Blueprint("student", __name__)


class EnrollmentStatusUnavailable(Exception):
    """The current enrollment state could not be established."""


# App-wide: "/" and the app login read the status too (auth._redirect_by_role).
@student_bp.app_errorhandler(EnrollmentStatusUnavailable)
def enrollment_status_unavailable(error):
    # Standalone response: rendering the shared layout would query status again.
    return Response(
        '<!doctype html><html lang="th"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>ตรวจสอบสถานะไม่สำเร็จ</title><body>'
        '<h1>ตรวจสอบสถานะลงทะเบียนไม่สำเร็จ</h1>'
        '<p>กรุณาลองใหม่อีกครั้งในภายหลัง</p><a href="">ลองใหม่</a>'
        '</body></html>',
        status=503, mimetype="text/html", headers={"Cache-Control": "no-store"},
    )


def _enrollment_status():
    try:
        return _load_enrollment_status()
    except Exception as error:
        raise EnrollmentStatusUnavailable() from error


def _load_enrollment_status():
    """Share a fresh status read within this request, never across sessions."""
    user_id = session["user_id"]
    cache = g.setdefault("enrollment_status", {})
    use_cache = current_app.config.get("ENROLLMENT_STATUS_CACHE", True)
    if use_cache and user_id in cache:
        return cache[user_id]
    from app.services import face_engine
    if face_engine.active_engine() == "arcface":
        # v2: enrolled means a completed face_enrollments row for the active model.
        from app.services import face_store
        status = {"is_enrolled": face_store.is_enrolled(
            supabase_admin, user_id, face_engine.model_version()), "baseline_ear": None}
    elif current_app.config.get("ENROLLMENT_STATUS_RPC", False):
        result = execute_status_query(supabase_admin.rpc(
            "get_enrollment_status", {"p_user_id": user_id}))
        rows = result.data if result else None
        status = rows[0] if rows else {"is_enrolled": False, "baseline_ear": None}
        if type(status.get("is_enrolled")) is not bool:
            raise ValueError("Invalid enrollment status response")
    else:
        result = execute_status_query(supabase_admin.table("student_biometrics")
            .select("face_embeddings, baseline_ear, consent_given")
            .eq("user_id", user_id).maybe_single())
        bio = result.data if result else None
        status = {
            "is_enrolled": bool(bio and bio.get("face_embeddings") and bio.get("consent_given")),
            "baseline_ear": bio.get("baseline_ear") if bio else None,
        }
    if use_cache:
        cache[user_id] = status
    return status


@student_bp.before_request
def prevent_completed_enrollment():
    """Do not allow completed students to restart or overwrite enrollment."""
    if request.endpoint not in {
        "student.enroll_face", "student.record_consent", "student.api_enroll",
        "student.api_spoof_check", "student.api_reset_liveness",
        "student.api_liveness_challenge", "student.api_liveness_verify",
        "student.api_enroll_challenge",
    } or session.get("user_role") != "student" or not session.get("user_id"):
        return None
    try:
        status = _enrollment_status()
    except Exception:
        if request.endpoint == "student.enroll_face":
            return enrollment_status_unavailable(None)
        return jsonify(status="error", message="ตรวจสอบสถานะลงทะเบียนไม่สำเร็จ กรุณาลองใหม่"), 503
    if status["is_enrolled"]:
        if request.endpoint == "student.enroll_face":
            flash("คุณลงทะเบียนใบหน้าสำเร็จแล้ว", "info")
            return redirect(url_for("student.dashboard"))
        return jsonify(status="already_enrolled", message="คุณลงทะเบียนใบหน้าสำเร็จแล้ว ไม่สามารถลงทะเบียนซ้ำได้"), 409


@student_bp.context_processor
def enrollment_navigation():
    if session.get("user_role") != "student" or not session.get("user_id"):
        return {}
    try:
        return {"can_enroll_face": not _enrollment_status()["is_enrolled"]}
    except Exception:
        return {"can_enroll_face": False}

# ─── Enrollment thresholds ────────────────────────────────────────────────────
MAX_RETRY             = 3      # max outlier-retry rounds (server-enforced — A4)
CONSENT_VERSION_V2    = "1.3"  # v2 notice: 7 templates (5 poses) + thumbnail, teacher can see the photo
LIVENESS_MAX_AGE_S    = 15 * 60  # a passed head-turn challenge is valid this long


def _liveness_verified():
    """True if this session passed the server-verified head-turn challenge recently."""
    verified_at = session.get("liveness_verified_at")
    return bool(verified_at) and 0 <= time.time() - verified_at <= LIVENESS_MAX_AGE_S

# ─── Audit logger (D1) ───────────────────────────────────────────────────────
_audit = logging.getLogger("smartcheck.enrollment")


def _safe_ip():
    """Client IP for audit and consent records.

    X-Forwarded-For is trusted only through ProxyFix (TRUSTED_PROXY_HOPS).
    Reading its first entry here let any client write an arbitrary IP into
    consent_logs.
    """
    return request.remote_addr or "unknown"


def _log(student_id, step, result, details=""):
    """D1: structured audit log for every enrollment pipeline step."""
    ip = _safe_ip()
    ua = request.headers.get("User-Agent", "unknown")[:80]
    _audit.info(f"student={student_id} step={step} result={result} details={details} ip={ip} ua={ua}")


# ─────────────────────────────────────────────────────────────────────────────
# Page routes
# ─────────────────────────────────────────────────────────────────────────────

@student_bp.route("/dashboard")
@login_required
@role_required("student")
def dashboard():
    user_id = session["user_id"]
    board_read = _board_reads.submit(_today_board_reads, user_id, supabase_admin)
    enrolled = _enrollment_status()["is_enrolled"]
    try:
        sessions, attendance, now_th = board_read.result()
    except Exception as e:   # the home page still opens; the board is just empty
        _audit.warning("[DASHBOARD] today board read failed: %s", type(e).__name__)
        import datetime as _dt_mod
        sessions, attendance = [], []
        now_th = _dt_mod.datetime.now(_dt_mod.timezone(_dt_mod.timedelta(hours=7)))
    board = today_board(sessions, attendance, now_th, current_app.config)
    _add_room_boards(board, sessions)
    # Phase 31: the room-range pill shows "in room" by signal strength, not just "heard".
    from app.services import room_boards
    from app.routes.api_checkin import RSSI_UNCERTAIN_DB
    hero = board_hero(board)
    hero_rssi_cuts = (room_boards.measured_cuts(supabase_admin, hero.get("room"))
                      if hero and hero.get("board") else {})
    return render_template("student/dashboard.html", enrolled=enrolled,
                           needs_reenroll=not enrolled and _has_legacy_enrollment(user_id),
                           board=board, hero=hero, today_label=thai_day_label(now_th),
                           hero_rssi_cuts=hero_rssi_cuts, rssi_band=RSSI_UNCERTAIN_DB,
                           board_states={row["id"]: board_state_key(row) for row in board},
                           board_starts=[row["start_time"] for row in board if row["state"] == "waiting"])


@student_bp.route("/account")
@login_required
@role_required("student")
def account():
    """The บัญชี tab: am I set up (face, notifications), then password and logout."""
    from app.models.user_model import get_user_by_id
    user_read = _page_reads.submit(get_user_by_id, session["user_id"])   # alongside the status read
    try:
        enrolled = _enrollment_status()["is_enrolled"]
    except EnrollmentStatusUnavailable:
        enrolled = None   # the page still opens; it says the status could not be read
    user = user_read.result()
    if not user:
        # Deleted while logged in: log out instead of a broken page (2026-12-09).
        from app.routes.auth import end_session
        return end_session()
    from app.services import academic
    try:
        study = academic.profile(user)   # faculty / major / year, read-only for students
    except Exception:
        study = None                     # the page still opens without it
    return render_template("student/account.html", user=user, enrolled=enrolled, study=study)


@student_bp.route("/attendance")
@login_required
@role_required("student")
def attendance():
    """สถานะการเข้าเรียน: per course, attended out of the term's classes against the exam rule."""
    from datetime import datetime
    from app.services import attendance_summary
    from app.services.attendance_export import TZ
    # ?term=<id> looks back at a past term (2026-12-02); the current term by default.
    terms, finished = [], False
    try:
        from app.services import academic
        today = datetime.now(TZ).date()
        terms = academic.started_terms(supabase_admin, today)
        for t in terms:
            t["finished"] = academic.term_finished(t, today)
        term = next((t for t in terms if t["id"] == request.args.get("term")), None)             or (terms[0] if terms else None)
        finished = academic.term_finished(term, today)
        courses = (attendance_summary.student_overview(
            supabase_admin, session["user_id"], term, today,
            strict=bool(terms) and term["id"] != terms[0]["id"]) if term else [])
        failed = False
    except Exception as e:
        _audit.warning("[ATTENDANCE] summary read failed: %s", type(e).__name__)
        term, courses, failed = None, [], True
    return render_template("student/attendance.html", term=term, courses=courses, failed=failed,
                           terms=terms, finished=finished,
                           min_pct=attendance_summary.MIN_ATTENDANCE_PCT)


@student_bp.route("/today.json")
# Own limit: the home page polls every 15 s while a class is still to open (240/hour
# would pass the 200/hour default 50 minutes in).
@_limiter.limit("20 per minute")
@login_required
@role_required("student")
def today_states():
    """{session id: state} for today's board, so the home page notices a class opening."""
    try:
        sessions, attendance, now_th = _today_board_reads(session["user_id"], supabase_admin)
    except Exception as e:
        _audit.warning("[DASHBOARD] today states read failed: %s", type(e).__name__)
        return jsonify(ok=False), 503
    board = today_board(sessions, attendance, now_th, current_app.config)
    return jsonify(ok=True, states={row["id"]: board_state_key(row) for row in board},
                   checked={row["id"]: {"status": row["attendance"].get("status"),
                                        "check_in_at": row["attendance"].get("check_in_at")}
                            for row in board if row.get("attendance")})


_TH_DAYS = ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"]
_TH_MONTHS = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]


def thai_day_label(moment):
    """'วันศุกร์ 6 พ.ย.' for the page head."""
    return f"วัน{_TH_DAYS[moment.weekday()]} {moment.day} {_TH_MONTHS[moment.month - 1]}"


def _today_board_reads(user_id, client):
    """(today's sessions of the student's courses, their attendance rows, now in Thai time).

    Two reads side by side, each joined to what it depends on. They used to run one
    after another (enrolments, then sessions, then attendance: 3 round trips of
    ~125 ms; measured 2026-11-10), and the home page polls this every 15 s.
    """
    import datetime as _dt_mod
    now_th = _dt_mod.datetime.now(_dt_mod.timezone(_dt_mod.timedelta(hours=7)))
    day = now_th.replace(hour=0, minute=0, second=0, microsecond=0)
    start, end = day.isoformat(), (day + _dt_mod.timedelta(days=1)).isoformat()
    sessions_read = _page_reads.submit(lambda: (
        client.table("sessions")
        .select("*, courses!inner(code, name, course_enrollments!inner(student_id)), beacons(room_name, ble_room_code)")
        .eq("courses.course_enrollments.student_id", user_id)   # only the student's courses
        .gte("start_time", start).lt("start_time", end)
        .order("start_time").execute().data or []))
    attendance_read = _page_reads.submit(lambda: (
        client.table("attendance").select("session_id, status, check_in_at, sessions!inner(start_time)")
        .eq("student_id", user_id)
        .gte("sessions.start_time", start).lt("sessions.start_time", end)
        .execute().data or []))
    sessions = sessions_read.result()
    for s in sessions:
        (s.get("courses") or {}).pop("course_enrollments", None)   # join filter only
    today_ids = {s["id"] for s in sessions}
    attendance = [{"session_id": a["session_id"], "status": a.get("status"), "check_in_at": a.get("check_in_at")}
                  for a in attendance_read.result() if a["session_id"] in today_ids]
    return sessions, attendance, now_th


def _add_room_boards(board, sessions):
    """The class's board becomes every board of its room ("6601A,6601B"), for the scan."""
    from app.services import room_boards
    try:
        by_room = room_boards.codes_by_room(supabase_admin, [s.get("beacons") for s in sessions])
    except Exception as e:   # one board still works
        _audit.warning("[DASHBOARD] room boards read failed: %s", type(e).__name__)
        return
    beacons = {s["id"]: s.get("beacons") for s in sessions}
    for row in board:
        row["board"] = room_boards.room_codes(beacons.get(row["id"]), by_room) or row["board"]


def today_board(sessions, attendance, now_th, config):
    """Today's classes as boarding passes: state boarded / boarding / closed / waiting.

    boarding carries on_time_until (ISO) for the live "เหลือ" countdown, or None when
    the class opened before teacher-open mode (no window) and counts as late after 15 min.
    """
    from datetime import timezone
    from app.services import class_open
    now = now_th.astimezone(timezone.utc)
    seen = {a["session_id"]: a for a in attendance}
    board = []
    for s in sessions:
        row = {"id": s["id"], "code": (s.get("courses") or {}).get("code", ""),
               "name": (s.get("courses") or {}).get("name", ""),
               "room": (s.get("beacons") or {}).get("room_name", ""),
               "board": (s.get("beacons") or {}).get("ble_room_code") or "",
               "open": bool(s.get("is_open")),
               "start_time": s.get("start_time"), "on_time_until": None, "attendance": seen.get(s["id"])}
        if row["attendance"]:
            row["state"] = "boarded"
        elif s.get("is_open"):
            row["state"] = "boarding"
            until = class_open.on_time_until(s, config)
            row["on_time_until"] = until.isoformat() if until else None
            row["late_now"] = class_open.checkin_status(s, now, config) == "late"
        elif s.get("end_time"):
            row["state"] = "closed"
        else:
            row["state"] = "waiting"
        board.append(row)
    return board


def board_state_key(row):
    """What the home page shows for a class, as one string it compares on each poll:
    state, the recorded status (a teacher may change it, e.g. to absent), and ":open"
    while the class is open, so the page keeps polling after the student checked in."""
    attendance = row.get("attendance") or {}
    key = row["state"]
    if attendance:
        key += ":" + (attendance.get("status") or "")
    return key + (":open" if row.get("open") else "")


def board_hero(board):
    """The pass shown big: the class boarding now, else the next one, else the last one."""
    for state in ("boarding", "waiting"):
        for row in board:
            if row["state"] == state:
                return row
    return board[-1] if board else None


def _has_legacy_enrollment(user_id):
    """A completed FaceNet512 enrollment exists, but the active engine (arcface) cannot use it."""
    from app.services import face_engine
    if face_engine.active_engine() != "arcface":
        return False
    try:
        res = (supabase_admin.table("student_biometrics").select("enrolled_at, consent_given")
               .eq("user_id", user_id).maybe_single().execute())
        row = (res.data if res else None) or {}
        return bool(row.get("enrolled_at") and row.get("consent_given"))
    except Exception:
        return False


@student_bp.route("/enroll")
@login_required
@role_required("student")
def enroll_face():
    already_enrolled = _enrollment_status()["is_enrolled"]
    # Reset server-side retry counters when page is (re)loaded
    session.pop("enroll_retry", None)
    session.pop("consent_given_at", None)
    from app.services import face_engine
    if face_engine.active_engine() == "arcface":
        session.pop("enroll_v2_challenge", None)
        return render_template("student/enroll_face_v2.html", already_enrolled=already_enrolled)
    return render_template("student/enroll_face.html",
                           already_enrolled=already_enrolled)


@student_bp.route("/pdpa")
@login_required
@role_required("student")
def pdpa_notice():
    """Full PDPA notice for face enrollment (linked from the v2 consent screen)."""
    return render_template("student/pdpa.html", consent_version=CONSENT_VERSION_V2)


# Page reads that need no request context run here side by side: each one is a
# round trip to Supabase (~120 ms from Thailand to ap-south-1, 2026-11-02).
# Only request threads submit work, so no task ever waits on another task here.
from app.services.request_performance import ContextPool   # noqa: E402
_page_reads = ContextPool(ThreadPoolExecutor(max_workers=8, thread_name_prefix="page-read"))
# The home page runs _today_board_reads beside its enrollment check. That function
# waits on _page_reads tasks, so it gets its own pool: a task waiting for a place in
# the pool it is running in could wait for ever.
_board_reads = ContextPool(ThreadPoolExecutor(max_workers=8, thread_name_prefix="board-read"))


def _open_session_reads(user_id):
    """Start the two reads behind _open_sessions_today; returns (now in Thai time, reads)."""
    import datetime as _dt_mod
    _TH_S = _dt_mod.timezone(_dt_mod.timedelta(hours=7))
    _now_th = _dt_mod.datetime.now(_TH_S)
    _today_start = _now_th.replace(hour=0, minute=0, second=0, microsecond=0)
    _tomorrow_start = _today_start + _dt_mod.timedelta(days=1)
    client = supabase_admin
    sessions = _page_reads.submit(lambda: (
        client.table("sessions")
        .select("*, courses(id, code, name), beacons(uuid, room_name, ble_room_code, rssi_min)")
        .eq("is_open", True)
        .gte("start_time", _today_start.isoformat())
        .lt("start_time", _tomorrow_start.isoformat())
        .execute()
        .data or []
    ))
    courses = _page_reads.submit(lambda: {
        row["course_id"]
        for row in (
            client.table("course_enrollments")
            .select("course_id")
            .eq("student_id", user_id)
            .execute()
            .data or []
        )
    })
    return _now_th, (sessions, courses)


def _open_sessions_today(user_id, started=None):
    """(today's open sessions of the student's courses, their course ids, now in Thai time).

    started: the result of _open_session_reads, when the caller began the reads earlier.
    """
    _now_th, (sessions, courses) = started or _open_session_reads(user_id)
    enrolled_course_ids = courses.result()
    available_sessions = [s for s in sessions.result() if s["course_id"] in enrolled_course_ids]
    return available_sessions, enrolled_course_ids, _now_th


@student_bp.route("/start")
@login_required
@role_required("student")
def start():
    """Opening the Android app: straight to the class open for check-in now."""
    return redirect(start_target())


def start_target():
    """Where the app opens for this student (auth sends it there in one redirect).

    One open class not checked yet: its check-in page. Several: the class list.
    None (or no face enrolled yet): the dashboard.
    """
    user_id = session["user_id"]
    started = _open_session_reads(user_id)
    if _enrollment_status()["is_enrolled"]:
        available_sessions, _, _ = _open_sessions_today(user_id, started)
        ids = [s["id"] for s in available_sessions]
        checked = {
            row["session_id"]
            for row in (
                supabase_admin.table("attendance")
                .select("session_id")
                .eq("student_id", user_id)
                .in_("session_id", ids)
                .execute()
                .data or []
            )
        } if ids else set()
        unchecked = [i for i in ids if i not in checked]
        if len(unchecked) == 1:
            return url_for("student.checkin", session_id=unchecked[0])
        if unchecked:
            return url_for("student.checkin")
    return url_for("student.dashboard")


@student_bp.route("/checkin")
@login_required
@role_required("student")
def checkin():
    import datetime as _dt_mod
    user_id = session["user_id"]
    selected_id = request.args.get("session_id")

    # All of this page's reads start now and run alongside the enrollment check.
    started = _open_session_reads(user_id)
    client = supabase_admin
    checked_read = _page_reads.submit(lambda: (
        client.table("attendance")
        .select("id")
        .eq("session_id", selected_id)
        .eq("student_id", user_id)
        .limit(1)
        .execute()
    )) if selected_id else None
    # The class list's week table: its reads start now too (the check-in page has no table).
    week_reads = None if selected_id else _week_reads(user_id, started[0])

    status = _enrollment_status()
    if not status["is_enrolled"]:
        flash("กรุณาลงทะเบียนใบหน้าก่อน", "warning")
        return redirect(url_for("student.enroll_face"))

    available_sessions, enrolled_course_ids, _now_th = _open_sessions_today(user_id, started)
    session_data = next((s for s in available_sessions if s["id"] == selected_id), None)
    if selected_id and session_data is None:
        flash("คาบนี้ไม่เปิดเช็คชื่อหรือคุณไม่ได้ลงทะเบียน กรุณาเลือกคาบใหม่", "warning")
        return redirect(url_for("student.checkin"))

    already_checked = False
    if session_data:
        res = checked_read.result()
        if res and res.data and not current_app.config.get("CHECKIN_TEST_REPEAT"):
            already_checked = True

    from app.routes.api_checkin import RSSI_UNCERTAIN_DB as _rssi_band
    rssi_cuts = {}
    if session_data and session_data.get("beacons"):
        from app.services import room_boards
        beacon = session_data["beacons"]
        try:
            beacon["room_codes"] = room_boards.room_codes(
                beacon, room_boards.codes_by_room(supabase_admin, [beacon]))
        except Exception as e:   # the class's own board still works
            _audit.warning("[CHECKIN] room boards read failed: %s", type(e).__name__)
        # Phase 31: the measured boards' cuts, so the page can reject "outside" before the camera.
        rssi_cuts = room_boards.measured_cuts(supabase_admin, (beacon or {}).get("room_name"))

    if selected_id:
        # The check-in page shows no week table: skip its three reads.
        return render_template(
            "student/checkin.html",
            session_data=session_data,
            already_checked=already_checked,
            week_schedules=[],
            week_session_map={},
            checked_session_ids=set(),
            today_dow=_now_th.weekday(),
            rssi_cuts=rssi_cuts,
            rssi_band=_rssi_band,
        )

    schedules_read, week_sessions_read, week_checked_read = week_reads
    week_schedules = schedules_read.result()
    for sch in week_schedules:
        (sch.get("courses") or {}).pop("course_enrollments", None)   # join filter only
    week_sessions = week_sessions_read.result()
    week_ids = {s["id"] for s in week_sessions}
    checked_session_ids = {a["session_id"] for a in week_checked_read.result()
                           if a["session_id"] in week_ids}

    return render_template(
        "student/checkin_select.html", available_sessions=available_sessions,
        checked_session_ids=checked_session_ids, week_schedules=week_schedules,
        timetable=week_timetable(week_schedules, week_sessions, checked_session_ids,
                                 {s["id"] for s in available_sessions}, _now_th),
    )


def _week_reads(user_id, now_th):
    """Start the week table's reads: (schedules, this week's sessions, the student's check-ins).

    Each is joined to the student's own courses, so none waits for the course list.
    They used to follow it in two more steps (~125 ms each; measured 2026-11-10).
    """
    import datetime as _dt_mod
    monday = now_th.date() - _dt_mod.timedelta(days=now_th.weekday())
    start, end = f"{monday.isoformat()}T00:00:00+07:00", f"{(monday + _dt_mod.timedelta(days=6)).isoformat()}T23:59:59+07:00"
    client = supabase_admin
    mine = "courses.course_enrollments.student_id"
    schedules = _page_reads.submit(lambda: (
        client.table("schedules")
        .select("*, courses!inner(id, code, name, course_enrollments!inner(student_id)), beacons(room_name)")
        .eq(mine, user_id)
        .order("day_of_week")
        .execute()
        .data or []
    ))
    sessions = _page_reads.submit(lambda: (
        client.table("sessions")
        .select("id, course_id, is_open, start_time, end_time, courses!inner(course_enrollments!inner(student_id))")
        .eq(mine, user_id)
        .gte("start_time", start)
        .lte("start_time", end)
        .execute()
        .data or []
    ))
    checked = _page_reads.submit(lambda: (
        client.table("attendance")
        .select("session_id, sessions!inner(start_time)")
        .eq("student_id", user_id)
        .gte("sessions.start_time", start)
        .lte("sessions.start_time", end)
        .execute()
        .data or []
    ))
    return schedules, sessions, checked


TIMETABLE_FIRST_HOUR, TIMETABLE_LAST_HOUR = 7, 19   # the grid shows 07:00-19:00, Monday to Friday


def week_timetable(schedules, week_sessions, checked_ids, open_ids, now_th):
    """Monday-Friday columns of class blocks placed by time, for the timetable grid.

    Each block: code, room, start, end, top/height in % of 07:00-19:00, state
    (open / boarded / closed / upcoming) from this week's session for that slot,
    and session_id when it is open now. Classes outside the grid go to `outside`.
    """
    from datetime import datetime, timedelta, timezone
    th = timezone(timedelta(hours=7))
    slot_session = {}
    for s in week_sessions:
        if not s.get("start_time"):
            continue
        start = datetime.fromisoformat(s["start_time"].replace("Z", "+00:00")).astimezone(th)
        slot_session[(s["course_id"], start.weekday(), start.strftime("%H:%M"))] = s
    span = (TIMETABLE_LAST_HOUR - TIMETABLE_FIRST_HOUR) * 60
    days = [{"dow": d, "today": d == now_th.weekday(), "blocks": []} for d in range(5)]
    outside = []
    for sch in schedules:
        start, end = sch["start_time"][:5], sch["end_time"][:5]
        to_min = lambda hhmm: int(hhmm[:2]) * 60 + int(hhmm[3:5])   # noqa: E731
        top, bottom = to_min(start) - TIMETABLE_FIRST_HOUR * 60, to_min(end) - TIMETABLE_FIRST_HOUR * 60
        block = {"code": (sch.get("courses") or {}).get("code", ""), "name": (sch.get("courses") or {}).get("name", ""),
                 "room": (sch.get("beacons") or {}).get("room_name", ""), "start": start, "end": end,
                 "dow": sch["day_of_week"], "state": "upcoming", "session_id": None}
        sess = slot_session.get((sch["course_id"], sch["day_of_week"], start))
        if sess:
            if sess["id"] in checked_ids:
                block["state"] = "boarded"
            elif sess["id"] in open_ids:
                block["state"], block["session_id"] = "open", sess["id"]
            elif sess.get("end_time"):
                block["state"] = "closed"
        if sch["day_of_week"] > 4 or top < 0 or bottom > span or bottom <= top:
            outside.append(block)
            continue
        block["top"] = round(top / span * 100, 3)
        block["height"] = round((bottom - top) / span * 100, 3)
        days[sch["day_of_week"]]["blocks"].append(block)
    return {"days": days, "outside": outside,
            "hours": list(range(TIMETABLE_FIRST_HOUR, TIMETABLE_LAST_HOUR))}


# ─────────────────────────────────────────────────────────────────────────────
# A5: Consent endpoint — record PDPA consent server-side before enrollment
# ─────────────────────────────────────────────────────────────────────────────

@student_bp.route("/api/consent", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("10 per minute")
@csrf_protect
def record_consent():
    from datetime import datetime, timezone
    user_id = session["user_id"]
    now_iso = datetime.now(timezone.utc).isoformat()
    session["consent_given_at"] = now_iso
    session["consent_ip"]       = request.remote_addr
    _log(user_id, "consent", "recorded", f"at={now_iso}")

    # PDPA: persist consent record to DB (audit trail — never deleted)
    from app.services import face_engine
    version = CONSENT_VERSION_V2 if face_engine.active_engine() == "arcface" else "1.1"
    session.pop("consent_id", None)
    try:
        res = supabase_admin.table("consent_logs").insert({
            "user_id":          user_id,
            "consent_type":     "biometric_enrollment",
            "consent_given":    True,
            "consent_version":  version,
            "ip_address":       _safe_ip(),
            "user_agent":       request.headers.get("User-Agent", "")[:500],
        }).execute()
        rows = getattr(res, "data", None) or []
        if rows and isinstance(rows, list) and rows[0].get("id"):
            session["consent_id"] = rows[0]["id"]   # linked to the v2 enrollment row
    except Exception as consent_err:
        _log(user_id, "consent_db", "error", str(consent_err)[:80])
        # Non-fatal — session flag is backup; enrollment still allowed

    return jsonify({"status": "ok"})


# ─────────────────────────────────────────────────────────────────────────────
# Enrollment API
# ─────────────────────────────────────────────────────────────────────────────

@student_bp.route("/api/enroll", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("5 per minute")
@csrf_protect
def api_enroll():
    """
    Receive 5 frontal frames, run full anti-spoof pipeline, check consistency, save pending.

    Pipeline order (A1) — see docs/review/04-student.md "Enrollment Pipeline Order":
      1a. Consent check — session (consent_given_at)
      1b. Consent check — DB (latest consent_logs row)
      1c. Input: frame count == 5
      1d. Input: baseline_ear range + type
      1e. Retry limit: session["enroll_retry"] >= MAX_RETRY
      2.  DB attempt limit: atomic_enroll_attempt RPC (max 5/24h)
      3.  Zero-trust frame validation: server_validate_frame x5
      4.  Pre-duplicate check (vs session["liveness_embeddings"])
      5.  Decode all 5 frames (_decode_image)
      6.  Temporal variance: detect_static_image (logged only)
      7.  EAR std (client-reported, logged only — not blocking)
      8.  MiniFASNet Anti-Spoof: combined_spoof_score x5 (>=4/5 must pass)
      9.  Extract FaceNet512 embeddings (all 5 frames, face detection happens here)
      10. Embedding consistency check (B1: handles multi-outlier)
      11. Face continuity vs session["liveness_embeddings"] (CONTINUITY_THRESHOLD)
      12. Duplicate face check (A6: gray-zone logging)
      13. Save to DB (enrollment final) + profile image upload
    (Moiré / screen-texture FFT removed 2026-09-30: no separation on CelebA-Spoof,
    docs/evidence/eval-2026-09-30.)

    Response statuses:
      enrolled         : all 5 consistent, saved and final (consent_given=True)
      need_more        : single outlier or detect failure — frontend re-shoots that frame
      restart_capture  : ≥2 outliers — frontend resets Step 4 entirely
      error            : validation failure, max retries, duplicate
      spoof_detected   : any anti-spoof layer triggered
    """
    from app.services.face_service import (
        extract_embedding, check_embedding_consistency,
        max_similarity_multi,
        detect_static_image, combined_spoof_score, is_system_failure,
        _decode_image, server_validate_frame,
    )
    # M2: DUPLICATE_THRESHOLD and DUPLICATE_GRAY_ZONE defined at module level above — use those

    user_id = session["user_id"]
    data    = request.get_json()

    from app.services import face_engine
    if face_engine.active_engine() == "arcface":
        return _api_enroll_v2(user_id, request.get_json(silent=True))

    # ── 1. Validate ───────────────────────────────────────────────────────────
    # A5: consent must be recorded server-side via /api/consent before enrolling
    if not session.get("consent_given_at"):
        return jsonify({"status": "error", "message": "ต้องยินยอม PDPA ก่อน"}), 400

    # PDPA: verify consent exists in DB (session alone is insufficient — 1-hour expiry)
    # Bug fix: do NOT filter by consent_given=True — that silently skips withdrawn rows
    # and lets a user who withdrew consent re-enroll using a stale True row.
    # Instead, fetch the latest row unconditionally and check its value in Python.
    try:
        consent_check = (
            supabase_admin.table("consent_logs")
            .select("consent_given")
            .eq("user_id", user_id)
            .eq("consent_type", "biometric_enrollment")
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if not consent_check.data:
            _log(user_id, "enroll_consent", "no_db_record", "consent_logs empty")
            return jsonify({"status": "error", "message": "กรุณายอมรับข้อตกลงก่อนลงทะเบียน"}), 400
        # Explicit withdrawal check: if latest record is False → block enrollment
        if not consent_check.data[0].get("consent_given"):
            _log(user_id, "enroll_consent", "withdrawn", "latest consent_given=False")
            return jsonify({"status": "error",
                            "message": "คุณได้ถอนความยินยอมไปแล้ว กรุณายอมรับข้อตกลงใหม่ก่อนลงทะเบียน"}), 403
    except Exception as consent_err:
        _log(user_id, "enroll_consent", "db_error", str(consent_err)[:80])
        # Fail-close: DB error → deny enrollment to prevent bypassing consent requirement
        return jsonify({"status": "error", "message": "ไม่สามารถตรวจสอบความยินยอมได้ กรุณาลองใหม่"}), 500

    if not data:
        return jsonify({"status": "error", "message": "ไม่พบข้อมูล"}), 400

    face_images  = data.get("face_images", [])
    # L2: validate baseline_ear before float() — malformed value causes unhandled ValueError
    _raw_ear = data.get("baseline_ear")
    if _raw_ear is not None:
        try:
            baseline_ear = float(_raw_ear)
            if not (0.0 < baseline_ear < 1.0):
                baseline_ear = None  # out of plausible EAR range — ignore
        except (ValueError, TypeError):
            return jsonify({"status": "error", "message": "ข้อมูล baseline_ear ไม่ถูกต้อง"}), 400
    else:
        baseline_ear = None
    # A4: retry_count is server-enforced — ignore client-sent value
    retry_count = session.get("enroll_retry", 0)

    if len(face_images) != 5:
        return jsonify({"status": "error",
                        "message": f"ต้องการรูป 5 รูป (ได้รับ {len(face_images)})"}), 400

    # Server-verified head-turn challenge must pass first; browser checks alone
    # can be skipped by calling this API directly. Checked before the DB attempt
    # counter so an unverified request does not use up an attempt.
    if not _liveness_verified():
        _log(user_id, "enroll_liveness", "blocked", "no recent server-verified challenge")
        return jsonify({"status": "error",
                        "message": "กรุณาทำ Liveness Check ก่อน — กรุณาเริ่มใหม่"}), 400

    if retry_count >= MAX_RETRY:
        session.pop("enroll_retry", None)
        _log(user_id, "enroll_validate", "blocked", f"retry_count={retry_count}")
        return jsonify({
            "status":  "error",
            "message": f"ลองใหม่เกิน {MAX_RETRY} รอบ — กรุณาเริ่มลงทะเบียนใหม่",
        }), 400

    # ── 1b. DB-level enrollment attempt check ────────────────────────────────────
    DB_MAX_ATTEMPTS = 5
    try:
        rpc_res = supabase_admin.rpc(
            "atomic_enroll_attempt",
            {"p_user_id": user_id, "p_max": DB_MAX_ATTEMPTS, "p_window_h": 24},
        ).execute()
        if not rpc_res.data:
            raise RuntimeError("atomic_enroll_attempt returned no rows")
        row = rpc_res.data[0]
        db_attempts_now = row["current_attempts"]
        allowed         = row["allowed"]
        _log(user_id, "enroll_attempt", "counted",
             f"db_attempts={db_attempts_now}/{DB_MAX_ATTEMPTS}")
        if not allowed:
            _log(user_id, "enroll_attempt", "db_blocked",
                 f"db_attempts={db_attempts_now}")
            return jsonify({
                "status":      "blocked",
                "message":     "ลงทะเบียนเกินจำนวนครั้งที่กำหนด กรุณาติดต่ออาจารย์",
                "db_attempts": db_attempts_now,
            }), 403
    except Exception as db_err:
        _log(user_id, "enroll_attempt", "db_error_blocked", str(db_err)[:80])
        return jsonify({
            "status":  "error",
            "message": "ไม่สามารถตรวจสอบสิทธิ์ได้ชั่วคราว กรุณาลองใหม่อีกครั้ง",
        }), 500

    # ── 2. Zero-trust frame validation (Sprint 2A) — before any DeepFace call ──
    for idx, img in enumerate(face_images):
        v = server_validate_frame(img)
        if not v["valid"]:
            _log(user_id, "frame_validate", "fail",
                 f"frame={idx+1} reason={v['reason']} meta={v['metadata']}")
            return jsonify({
                "status":       "error",
                "failed_frame": idx + 1,
                "reason":       v["reason"],
                "message":      f"รูปที่ {idx+1} ไม่ถูกต้อง ({v['reason']}) — กรุณาถ่ายใหม่",
            }), 400

    # ── 2b. Pre-Duplicate Check (ใช้ liveness_embeddings จาก session) ───────────
    # รันก่อน spoof checks ทั้งหมด เพื่อให้ผู้ใช้เห็น "duplicate" แทน "spoof_detected"
    # เมื่อส่งใบหน้าที่ลงทะเบียนไปแล้ว liveness_embeddings ถูก extract ไว้ใน session
    # ระหว่าง liveness check (FaceNet512 512-D) — ใช้ซ้ำได้โดยไม่ต้องรัน DeepFace เพิ่ม
    _pre_dup_embs = session.get("liveness_embeddings", [])
    if _pre_dup_embs:
        try:
            _pre_dup_offset = 0
            _pre_dup_found  = False
            while not _pre_dup_found:
                _pre_batch = (
                    supabase_admin.table("student_biometrics")
                    .select("user_id, face_embeddings")
                    .not_.is_("face_embeddings", "null")
                    .neq("user_id", user_id)
                    .range(_pre_dup_offset, _pre_dup_offset + 49)
                    .execute()
                    .data or []
                )
                if not _pre_batch:
                    break
                for _bio in _pre_batch:
                    _stored = _bio.get("face_embeddings") or []
                    if not _stored:
                        continue
                    for _emb in _pre_dup_embs:
                        _sim = max_similarity_multi(_emb, _stored)
                        if _sim >= DUPLICATE_THRESHOLD:
                            _log(user_id, "pre_duplicate_check", "blocked",
                                 f"sim={_sim:.4f} other_user={_bio['user_id']}")
                            _pre_dup_found = True
                            break
                    if _pre_dup_found:
                        break
                if _pre_dup_found or len(_pre_batch) < 50:
                    break
                _pre_dup_offset += 50
            if _pre_dup_found:
                return jsonify({
                    "status":  "duplicate",
                    "message": "ใบหน้านี้ถูกลงทะเบียนในระบบแล้ว",
                }), 400
            _log(user_id, "pre_duplicate_check", "pass",
                 f"liveness_embs={len(_pre_dup_embs)}")
        except Exception as _pre_dup_err:
            # Non-fatal — ถ้า pre-check crash ให้ดำเนินการต่อ (definitive check ที่ step 12 จะรับ)
            _log(user_id, "pre_duplicate_check", "error", str(_pre_dup_err)[:80])

    # ── 3. Decode all frames once (shared across checks below) ───────────────
    try:
        raw_frames = [_decode_image(img) for img in face_images]
    except Exception as e:
        return jsonify({"status": "error", "message": "ไม่สามารถอ่านรูปภาพได้"}), 400

    # ── 5b. Temporal variance — detect static photo / phone screen ───────────
    try:
        temporal = detect_static_image(raw_frames)
        _log(user_id, "temporal_var",
             "static_log_only" if temporal["is_static"] else "pass_log_only",
             f"variance={temporal['temporal_variance']} "
             "reference_threshold=4.0 decision=log_only")
    except Exception as e:
        _log(user_id, "temporal_var", "error_log_only",
             f"error={str(e)[:80]} decision=log_only")

    # ── 5c. EAR temporal variance — client-reported (defence-in-depth) ───────
    # Blocking disabled: passive 5-frame (1.25s) capture does not guarantee blink,
    # causing high FRR for real users. EAR is logged only for audit/future tuning.
    _raw_ear_std = data.get("ear_std")
    try:
        ear_std = float(_raw_ear_std) if _raw_ear_std not in (None, "") else None
        if ear_std is not None and not np.isfinite(ear_std):
            ear_std = None
    except (ValueError, TypeError):
        ear_std = None
    if ear_std is None:
        _log(user_id, "ear_std", "absent",
             "ear_std=absent (blocking disabled for passive capture)")
    else:
        _log(user_id, "ear_std", "low_but_pass" if ear_std < 0.003 else "pass",
             f"ear_std={ear_std:.5f} (blocking disabled for passive capture)")

    # ── 6. MiniFASNet Anti-Spoof (A2: all 5 frames) — fail-close ─────────────
    # Require MIN_SPOOF_PASS frames to pass; exception = fail, not skip
    # Uses the full combined_spoof_score() result so is_system_failure() can tell "Fasnet crashed" apart from "Fasnet said spoof"
    # — F-16, docs/review/10-moire-frr-investigation.md §16. raw_frames[idx] is
    # already-decoded (step 3 above) — no need to re-decode face_images[idx].
    MIN_SPOOF_PASS = 4   # at least 4/5 frames must clear MiniFASNet
    spoof_pass_count = 0
    first_spoof_frame = None
    any_system_failure = False
    for idx in range(len(raw_frames)):
        try:
            spoof_result = combined_spoof_score(raw_frames[idx])
            is_real = spoof_result["is_real"]
            _log(user_id, "minifasnet", "pass" if is_real else "spoof", f"frame={idx+1}")
            if not is_real:
                if is_system_failure(spoof_result):
                    any_system_failure = True
                if first_spoof_frame is None:
                    first_spoof_frame = idx + 1
                # ไม่หยุดทันที — นับต่อเพื่อ fail_close threshold
            else:
                spoof_pass_count += 1
        except Exception as e:
            _log(user_id, "minifasnet", "exception", f"frame={idx+1} {str(e)[:60]}")
            any_system_failure = True
            # Exception counts as fail — do NOT skip

    if spoof_pass_count < MIN_SPOOF_PASS:
        _log(user_id, "minifasnet", "fail_close",
             f"only {spoof_pass_count}/{len(raw_frames)} passed first_spoof={first_spoof_frame} "
             f"system_failure={any_system_failure}")
        if any_system_failure:
            # F-16: at least one frame failed because the anti-spoof system itself
            # was unavailable, not because it scored the frame as spoof. Retaking
            # photos can't fix this, so don't tell the user "spoof detected".
            return jsonify({
                "status":  "error",
                "message": "ระบบตรวจสอบใบหน้าขัดข้องชั่วคราว กรุณาลองใหม่อีกครั้ง หรือแจ้งเจ้าหน้าที่หากยังพบปัญหา",
            }), 503
        return jsonify({
            "status":       "spoof_detected",
            "failed_frame": first_spoof_frame,
            "reason":       "minifasnet",
            "message":      "ตรวจพบการปลอมแปลงใบหน้า — กรุณาใช้ใบหน้าจริงเท่านั้น",
        }), 400

    # ── 7. Extract FaceNet512 embeddings (face detection happens here) ────────
    embeddings     = []
    detector_crops = []
    failed_indices = []
    for idx, img_b64 in enumerate(face_images):
        try:
            embedding, extraction_meta = extract_embedding(img_b64, include_metadata=True)
            embeddings.append(embedding)
            detector_crop = extraction_meta.get("detector_crop")
            detector_crops.append({"frame": idx + 1, "crop": detector_crop})
            _log(user_id, "extract_embedding", "pass",
                 f"frame={idx+1} detector_crop={detector_crop}")
        except Exception as e:
            msg = str(e)
            no_face = "could not be detected" in msg or "numpy array" in msg
            _log(user_id, "extract_embedding", "no_face" if no_face else "error",
                 f"frame={idx+1} {msg[:80]}")
            failed_indices.append(idx)

    if failed_indices:
        all_failed = len(failed_indices) >= len(face_images)
        if all_failed:
            return jsonify({
                "status":       "error",
                "failed_frame": failed_indices[0] + 1,
                "reason":       "no_face_detected",
                "message":      "ตรวจจับใบหน้าไม่ได้เลย — กรุณาเพิ่มแสงและมองตรงกล้อง",
            }), 400
        # ≥2 frames undetectable → suspicious, block
        if len(failed_indices) >= 2:
            return jsonify({
                "status":       "spoof_detected",
                "failed_frame": failed_indices[0] + 1,
                "reason":       "no_face_multi",
                "message":      "ตรวจพบภาพที่ไม่ใช่ใบหน้าจริง — กรุณาลองใหม่อีกครั้ง",
            }), 400
        # Single frame failed → re-shoot that frame only
        new_retry = retry_count + 1
        session["enroll_retry"] = new_retry
        return jsonify({
            "status":          "need_more",
            "removed_indices": failed_indices,
            "failed_frame":    failed_indices[0] + 1,
            "message":         f"รูปที่ {failed_indices[0]+1} ชัดไม่พอ — ระบบจะถ่ายใหม่อัตโนมัติ",
        })

    # ── 8. Embedding consistency check (B1: multi-outlier aware) ─────────────
    # All five frames are frontal, so the strict 0.80 applies (the 0.75
    # cross-pose variant went with the circular flow, removed 2026-09-30).
    _consistency_threshold = 0.80
    _log(user_id, "consistency_threshold", "set",
         f"threshold={_consistency_threshold}")
    consistency = check_embedding_consistency(embeddings, threshold=_consistency_threshold)
    averages_by_index = {
        item["frame"] - 1: item["average"]
        for item in consistency["average_similarities"]
    }
    flagged_frames = [
        {
            "frame": idx + 1,
            "average": averages_by_index.get(idx),
            "threshold": _consistency_threshold,
            "reason": "average_below_threshold",
        }
        for idx in consistency["outlier_indices"]
    ]
    consistency_diagnostics = {
        "threshold": _consistency_threshold,
        "pairwise_scores": consistency["pairwise_scores"],
        "average_similarities": consistency["average_similarities"],
        "embedding_diagnostics": consistency["embedding_diagnostics"],
        "detector_crops": detector_crops,
        "flagged_indices_zero_based": consistency["outlier_indices"],
        "flagged_frames": flagged_frames,
        "classifier_reason": "per_frame_average_below_threshold",
        "multi_outlier": consistency["multi_outlier"],
    }
    _log(user_id, "consistency_diagnostics",
         "pass" if consistency["consistent"] else "fail",
         json.dumps(consistency_diagnostics, separators=(",", ":"), sort_keys=True))
    if not consistency["consistent"]:
        _log(user_id, "consistency", "fail",
             f"min_score={consistency.get('min_score')} "
             f"outliers={consistency['outlier_indices']} "
             f"multi={consistency['multi_outlier']}")

        if consistency["multi_outlier"]:
            # ≥2 bad frames → reset capture entirely (B1)
            session.pop("enroll_retry", None)
            return jsonify({
                "status":  "restart_capture",
                "message": "ภาพไม่สม่ำเสมอ — กรุณาถ่ายภาพใหม่ทั้งหมด",
            })

        new_retry = retry_count + 1
        session["enroll_retry"] = new_retry
        outlier_num = consistency["outlier_indices"][0] + 1
        return jsonify({
            "status":          "need_more",
            "removed_indices": consistency["outlier_indices"],
            "message":         f"รูปที่ {outlier_num} ไม่สอดคล้อง — ถ่ายใหม่",
        })

    _log(user_id, "consistency", "pass")

    # ── 9a. Server-side Face Continuity Check ─────────────────────────────────
    # เปรียบเทียบแต่ละ embedding กับ liveness_embeddings จาก session (Step 2-3)
    # ป้องกัน client bypass ที่อาจ patch JS เพื่อส่งหน้าคนอื่นหลัง liveness ผ่าน
    liveness_embeddings = session.get("liveness_embeddings", [])
    if not liveness_embeddings:
        _log(user_id, "continuity", "blocked", "no liveness embeddings in session")
        return jsonify({
            "status":  "error",
            "message": "กรุณาทำ Liveness Check ก่อน — กรุณาเริ่มใหม่",
        }), 400

    # M1: use module-level CONTINUITY_THRESHOLD (defined at top of file)
    for idx, emb in enumerate(embeddings):
        max_sim = max(
            cosine_similarity(emb, ref) for ref in liveness_embeddings
        )
        if max_sim < CONTINUITY_THRESHOLD:
            _log(user_id, "continuity", "fail",
                 f"frame={idx+1} max_sim={max_sim:.4f} threshold={CONTINUITY_THRESHOLD}")
            return jsonify({
                "status":  "continuity_fail",
                "message": "ตรวจพบใบหน้าไม่ตรงกับ Liveness Check — กรุณาเริ่มใหม่",
            }), 400

    _log(user_id, "continuity", "pass",
         f"all {len(embeddings)} frames passed liveness_count={len(liveness_embeddings)}")

    # ── 9. Duplicate face check — batch pagination + early exit (A7) ─────────
    # ดึงทีละ 50 rows แทน full table scan เพื่อ O(batch) แทน O(N)
    BATCH_SIZE  = 50
    dup_offset  = 0
    dup_blocked = False
    while not dup_blocked:
        batch = (
            supabase_admin.table("student_biometrics")
            .select("user_id, face_embeddings")
            .not_.is_("face_embeddings", "null")
            .neq("user_id", user_id)
            .range(dup_offset, dup_offset + BATCH_SIZE - 1)
            .execute()
            .data or []
        )
        if not batch:
            break
        for bio in batch:
            stored = bio.get("face_embeddings") or []
            if not stored:
                continue
            for emb in embeddings:
                sim = max_similarity_multi(emb, stored)
                if sim >= DUPLICATE_THRESHOLD:
                    _log(user_id, "duplicate_check", "blocked",
                         f"sim={sim:.4f} other_user={bio['user_id']}")
                    dup_blocked = True
                    break
                if DUPLICATE_GRAY_ZONE[0] <= sim < DUPLICATE_THRESHOLD:
                    _audit.info(
                        f"[DUPLICATE_GRAY_ZONE] student={user_id} "
                        f"other={bio['user_id']} sim={sim:.4f}"
                    )
            if dup_blocked:
                break
        if len(batch) < BATCH_SIZE:
            break   # last page
        dup_offset += BATCH_SIZE

    if dup_blocked:
        return jsonify({
            "status":  "duplicate",
            "message": "ใบหน้านี้ถูกลงทะเบียนในระบบแล้ว",
        }), 400

    _log(user_id, "duplicate_check", "pass")

    # ── 10. Save embeddings — finalize immediately (self-verify step removed) ────
    from datetime import datetime, timezone
    import base64 as _b64

    now_iso = datetime.now(timezone.utc).isoformat()

    integrity_hash = None
    try:
        integrity_hash = compute_embedding_integrity_hash(
            user_id,
            embeddings,
            current_app.config["EMBEDDING_INTEGRITY_SALT"],
        )
    except Exception as ih_err:
        _log(user_id, "integrity_hash", "warning", str(ih_err)[:80])

    try:
        supabase_admin.table("student_biometrics").upsert({
            "user_id":         user_id,
            "face_embeddings": embeddings,
            "baseline_ear":    baseline_ear,
            "baseline_ear_metric": "pixel-v1" if baseline_ear is not None and data.get("baseline_ear_metric") == "pixel-v1" else None,
            "consent_given":   True,
            "consent_at":      session.get("consent_given_at") or now_iso,
            "enrolled_at":     now_iso,
            "integrity_hash":  integrity_hash,
            "verify_attempts": 0,
        }, on_conflict="user_id").execute()
    except Exception as error:
        if "already_enrolled" in str(error):
            return jsonify(status="already_enrolled", message="Enrollment already completed"), 409
        raise

    # Upload first capture frame as profile image (non-fatal)
    try:
        raw = face_images[0].split(",")[1] if "," in face_images[0] else face_images[0]
        face_path = f"{user_id}.jpg"
        supabase_admin.storage.from_("face-images").upload(
            face_path, _b64.b64decode(raw),
            file_options={"content-type": "image/jpeg", "upsert": "true"},
        )
        supabase_admin.table("student_biometrics") \
            .update({"face_image_url": face_path}).eq("user_id", user_id).execute()
    except Exception as upload_err:
        _log(user_id, "image_upload", "warning", str(upload_err)[:80])

    session.pop("enroll_retry", None)
    _log(user_id, "enroll_save", "success")

    return jsonify({"status": "enrolled", "message": "ลงทะเบียนใบหน้าสำเร็จ!"})


# ─────────────────────────────────────────────────────────────────────────────
# Enrollment v2 (FACE_ENGINE=arcface): one camera session, server-issued turn
# ─────────────────────────────────────────────────────────────────────────────

@student_bp.route("/api/enroll/challenge", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("10 per minute")
@csrf_protect
def api_enroll_challenge():
    """Issue the random pose order for one v2 camera session (one /api/enroll attempt)."""
    from app.services import face_engine
    from app.services.enroll_v2 import new_challenge
    from app.services.liveness_challenge import CHALLENGE_TTL_S
    if face_engine.active_engine() != "arcface":
        return jsonify(status="error", message="ระบบลงทะเบียนแบบใหม่ยังไม่เปิดใช้ — แจ้งผู้ดูแลระบบ"), 404
    challenge = new_challenge()
    session["enroll_v2_challenge"] = challenge
    _log(session["user_id"], "enroll_v2_challenge", "issued", f"order={challenge['order']}")
    return jsonify(challenge_id=challenge["nonce"], order=challenge["order"],
                   expires_in=CHALLENGE_TTL_S)


COVER_CHECK_MAX_B64 = 400_000    # a 640x480 JPEG data URL is ~40-80 KB


@student_bp.route("/api/enroll/covered", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("120 per minute")
@csrf_protect
def api_enroll_covered():
    """Live hint while the camera is open: is the mouth covered or are glasses on?

    Advice only: it decides nothing. The attempt is judged again in /api/enroll
    (enroll_v2 step 6a) with the same rule. Only during a live challenge of this
    session; the frame is never stored or logged.
    """
    import secrets as _secrets
    import time as _time
    from app.services import enroll_v2, face_engine, face_occlusion
    from app.services.face_service import _decode_image
    from app.services.liveness_challenge import CHALLENGE_TTL_S
    data = request.get_json(silent=True) or {}
    challenge = session.get("enroll_v2_challenge") or {}
    image = data.get("image")
    if not isinstance(data.get("challenge_id"), str) or not challenge.get("nonce") \
            or not _secrets.compare_digest(data["challenge_id"], challenge["nonce"]) \
            or not 0 <= _time.time() - challenge.get("issued_at", 0) <= CHALLENGE_TTL_S:
        return jsonify(state="no_challenge"), 400
    if not isinstance(image, str) or len(image) > COVER_CHECK_MAX_B64:
        return jsonify(state="bad_image"), 400
    try:
        img = _decode_image(image)
        face = face_engine.detect_main(img)
    except face_engine.MultipleFacesError:
        return jsonify(state="multiple_faces")
    except face_engine.NoFaceError:
        return jsonify(state="no_face")
    except Exception:
        return jsonify(state="bad_image"), 400
    try:
        reason = enroll_v2.covered_reason(face_occlusion.visible(img, face["bbox"]))
    except Exception as error:
        _log(session["user_id"], "enroll_covered", "unavailable", type(error).__name__)
        return jsonify(state="unknown"), 503
    return jsonify(state=reason or "clear")


def _consent_id_or_error(user_id):
    """(consent_id, None) when the latest consent row is a grant; (None, response) otherwise. Fail-closed."""
    if not session.get("consent_given_at"):
        return None, (jsonify(status="error", message="ยังไม่ได้ยินยอม PDPA หรือเปิดหน้านี้ค้างไว้นาน — รีเฟรชหน้า แล้วติ๊กยินยอมก่อนเริ่ม"), 400)
    try:
        rows = (supabase_admin.table("consent_logs")
                .select("id, consent_given")
                .eq("user_id", user_id)
                .eq("consent_type", "biometric_enrollment")
                .order("created_at", desc=True)
                .limit(1)
                .execute()).data
    except Exception as error:
        _log(user_id, "enroll_v2_consent", "db_error", type(error).__name__)
        return None, (jsonify(status="error", message="ตรวจสอบการยินยอมไม่ได้ (ติดต่อฐานข้อมูลไม่ได้ชั่วคราว) — รอสักครู่แล้วกดลองใหม่"), 500)
    if not rows or not rows[0].get("consent_given"):
        _log(user_id, "enroll_v2_consent", "missing_or_withdrawn")
        return None, (jsonify(status="error", message="ไม่พบการยินยอม PDPA ของคุณ หรือถอนความยินยอมไปแล้ว — รีเฟรชหน้าแล้วติ๊กยินยอมใหม่"), 400)
    return rows[0].get("id") or session.get("consent_id"), None


def _enroll_v2_fail(user_id, fail):
    """Answer one failed attempt; three retryable failures in a session send the student to staff."""
    _log(user_id, "enroll_v2", "fail", f"code={fail.code} detail={fail.detail}")
    if not fail.retry:
        return jsonify(status="blocked" if fail.code == "duplicate" else "error",
                       message=fail.fix, contact_staff=fail.code == "duplicate"), fail.http
    failures = session.get("enroll_retry", 0) + 1
    session["enroll_retry"] = failures
    if failures >= MAX_RETRY:
        session.pop("enroll_retry", None)
        return jsonify(status="error", contact_staff=True,
                       message=f"ลงทะเบียนไม่สำเร็จ {MAX_RETRY} ครั้งติดกัน — กรุณาลงทะเบียนต่อหน้าอาจารย์หรือผู้ช่วยสอน (TA)",
                       fix=fail.fix), fail.http
    return jsonify(status="retry", fix=fail.fix, attempts_left=MAX_RETRY - failures), fail.http


def _api_enroll_v2(user_id, data):
    """POST /student/api/enroll under FACE_ENGINE=arcface. See app/services/enroll_v2.py."""
    import base64 as _b64
    from app.services import enroll_v2, face_engine, face_occlusion, face_store
    from app.services.face_service import (
        server_validate_frame, _decode_image, combined_spoof_score, is_system_failure,
    )
    from app.services.security_service import compute_template_integrity_hash, log_audit_event

    consent_id, error = _consent_id_or_error(user_id)
    if error:
        return error
    challenge = session.pop("enroll_v2_challenge", None)   # one attempt per challenge
    try:
        frames = enroll_v2.parse_frames(data, challenge)
    except enroll_v2.EnrollFail as fail:
        return _enroll_v2_fail(user_id, fail)

    daily_max = current_app.config.get("ENROLL_DAILY_MAX", 5)
    try:
        rpc_res = supabase_admin.rpc(
            "atomic_enroll_attempt", {"p_user_id": user_id, "p_max": daily_max, "p_window_h": 24}).execute()
        if not rpc_res.data:
            raise RuntimeError("atomic_enroll_attempt returned no rows")
        if not rpc_res.data[0]["allowed"]:
            _log(user_id, "enroll_attempt", "db_blocked", f"db_attempts={rpc_res.data[0]['current_attempts']}")
            return jsonify(status="blocked", contact_staff=True,
                           message=f"วันนี้ลองลงทะเบียนครบจำนวนแล้ว (ได้ {daily_max} ครั้งใน 24 ชั่วโมง) — ลองใหม่พรุ่งนี้ หรือติดต่ออาจารย์"), 403
    except Exception as db_err:
        _log(user_id, "enroll_attempt", "db_error_blocked", type(db_err).__name__)
        return jsonify(status="error", message="ตรวจสิทธิ์การลงทะเบียนไม่ได้ (ติดต่อฐานข้อมูลไม่ได้ชั่วคราว) — รอสักครู่แล้วกดลองใหม่"), 500

    model_version = face_engine.model_version()
    thresholds = {k: face_engine.threshold(k) for k in face_engine.ARCFACE_THRESHOLD_KEYS}
    deps = {
        "validate": server_validate_frame, "decode": _decode_image, "analyze": face_engine.analyze,
        "spoof": combined_spoof_score, "is_system_failure": is_system_failure,
        "match": lambda emb: face_store.match_duplicates(supabase_admin, emb, model_version, user_id, limit=3),
        "occlusion": face_occlusion.visible,
    }
    try:
        result = enroll_v2.check(frames, challenge, deps, thresholds,
                                 log=lambda step, details: _log(user_id, step, "measured", details))
    except enroll_v2.EnrollFail as fail:
        if fail.code == "duplicate":
            # The matched account stays server-side: audit row + log, generic message to the client.
            log_audit_event(supabase_admin, actor_id=user_id, actor_role="student",
                            event_type="face_duplicate_blocked", target_id=user_id,
                            metadata={**(fail.detail or {}), "model_version": model_version})
        return _enroll_v2_fail(user_id, fail)

    kept = result["kept"]
    embeddings = [f["face"]["embedding"] for f in kept]
    integrity_hash = compute_template_integrity_hash(
        user_id, model_version, embeddings, current_app.config["EMBEDDING_INTEGRITY_SALT"])
    templates = [{"embedding": f["face"]["embedding"], "det_score": round(f["face"]["det_score"], 4),
                  "face_px": f["face"]["face_px"], "yaw_deg": round(f["face"]["yaw_deg"], 1),
                  "pose": f["pose"]} for f in kept]
    try:
        face_store.complete_enrollment(supabase_admin, user_id, model_version, consent_id,
                                       integrity_hash, None, templates,
                                       dup_threshold=thresholds["ARCFACE_DUP_THRESHOLD"])
    except face_store.DuplicateFace as dup:
        # Another account with this face was saved after the check above (same moment).
        log_audit_event(supabase_admin, actor_id=user_id, actor_role="student",
                        event_type="face_duplicate_blocked", target_id=user_id,
                        metadata={**dup.detail, "model_version": model_version, "stage": "save"})
        return _enroll_v2_fail(user_id, enroll_v2.EnrollFail("duplicate", retry=False, detail=dup.detail))
    except Exception as save_err:
        if "already_enrolled" in str(save_err):
            return jsonify(status="already_enrolled", message="คุณลงทะเบียนใบหน้าสำเร็จแล้ว"), 409
        _log(user_id, "enroll_v2_save", "error", type(save_err).__name__)
        return jsonify(status="error", message="ตรวจใบหน้าผ่านแล้ว แต่บันทึกลงฐานข้อมูลไม่สำเร็จ — รอสักครู่แล้วกดลองใหม่ ถ้ายังไม่ได้ให้แจ้งผู้ดูแลระบบ"), 500

    # Best frontal frame as the private thumbnail (teacher view). Non-fatal, like the v1 photo.
    # Own path, so the legacy photo ({user_id}.jpg) is not overwritten.
    face_path = f"v2/{user_id}.jpg"
    try:
        thumb = result["thumbnail"]["image"]
        raw = thumb.split(",", 1)[1] if "," in thumb else thumb
        supabase_admin.storage.from_("face-images").upload(
            face_path, _b64.b64decode(raw), file_options={"content-type": "image/jpeg", "upsert": "true"})
        supabase_admin.table("face_enrollments").update({"thumbnail_path": face_path}) \
            .eq("student_id", user_id).execute()
    except Exception as upload_err:
        _log(user_id, "image_upload", "warning", type(upload_err).__name__)

    session.pop("enroll_retry", None)
    _log(user_id, "enroll_v2", "success", f"model_version={model_version} templates={len(kept)}")
    return jsonify(status="enrolled", message="ลงทะเบียนใบหน้าสำเร็จ!")


# ─────────────────────────────────────────────────────────────────────────────
# Inline Spoof Check API (Step 2, 3, 4 of enrollment)
# ─────────────────────────────────────────────────────────────────────────────

@student_bp.route("/api/spoof_check", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("30 per minute")
@csrf_protect
def api_spoof_check():
    """
    Single-frame spoof check for enrollment flow.
    Called ~8 times per enrollment (Step 2×1, Step 3×2, Step 4×5).

    ถ้า is_real=True → เก็บ embedding ลง session["liveness_embeddings"] (server-side)
    Response: { is_real, message } — ไม่ส่ง embedding กลับ client
    """
    import base64 as _b64
    from app.services.face_service import (
        spoof_check_with_embedding, server_validate_frame, _decode_image,
    )

    user_id = session["user_id"]
    data    = request.get_json()
    img_b64 = (data or {}).get("image")

    if not img_b64:
        return jsonify({"is_real": False,
                        "message": "ไม่พบรูปภาพ"}), 400

    # ── 1. Zero-trust frame validation ───────────────────────────────────────
    v = server_validate_frame(img_b64)
    if not v["valid"]:
        metadata = v.get("metadata", {})
        diagnostic_fields = [f"reason={v['reason']}"]
        for key in ("size_kb", "dimensions", "laplacian_var", "B_std", "G_std", "R_std"):
            if key in metadata:
                diagnostic_fields.append(f"{key}={metadata[key]}")
        _log(user_id, "spoof_check", "frame_invalid", " ".join(diagnostic_fields))
        return jsonify({"is_real": False,
                        "message": "รูปภาพไม่ถูกต้อง"}), 400

    # ── 2. Decode once — shared by all checks below ───────────────────────────
    try:
        raw = _decode_image(img_b64)
    except Exception as e:
        return jsonify({"is_real": False,
                        "message": "อ่านรูปภาพไม่ได้"}), 400

    # ── 5. Accumulated temporal variance (สะสม thumbnail ใน session) ─────────
    # เก็บ 64×64 grayscale PNG (~1-2 KB ต่อเฟรม) เพื่อเช็ค inter-frame variance
    try:
        gray_small = cv2.resize(
            cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), (64, 64)
        )
        _, buf = cv2.imencode(".png", gray_small)
        thumb_b64 = _b64.b64encode(buf.tobytes()).decode("utf-8")

        acc = session.get("spoof_check_acc", [])
        acc.append(thumb_b64)
        acc = acc[-6:]   # สะสมไม่เกิน 6 เฟรม (Steps 2–3–4 รวมกัน)
        session["spoof_check_acc"] = acc

        if len(acc) >= 3:
            frames_gray = []
            for tb in acc:
                arr = np.frombuffer(_b64.b64decode(tb), dtype=np.uint8)
                g = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                if g is not None:
                    frames_gray.append(g.astype(np.float32))

            if len(frames_gray) >= 3:
                stack    = np.stack(frames_gray, axis=0)
                mean_var = float(np.mean(np.std(stack, axis=0)))
                _log(user_id, "liveness_temporal",
                     "static_log_only" if mean_var < 6.0 else "pass_log_only",
                     f"variance={mean_var:.3f} frames={len(frames_gray)} "
                     "reference_threshold=6.0 decision=log_only")
    except Exception as e:
        _log(user_id, "liveness_temporal", "error", str(e)[:80])

    # ── 6. DeepFace face detection + embedding ────────────────────────────────
    try:
        result = spoof_check_with_embedding(img_b64)
    except Exception as e:
        _log(user_id, "spoof_check", "exception", str(e)[:80])
        return jsonify({"is_real": False,
                        "message": "ไม่สามารถตรวจสอบได้ กรุณาลองใหม่อีกครั้ง"}), 500

    # ถ้า real face → บันทึก embedding ลง session (สำหรับ server-side continuity check)
    # Only after the head-turn challenge passed, and only for the same face: the
    # reference set starts from challenge frames and each addition must match it,
    # so a still image sent here later cannot become the continuity reference.
    stored = session.get("liveness_embeddings", [])
    if (result["is_real"] and result.get("embedding") and _liveness_verified() and stored
            and max(cosine_similarity(result["embedding"], ref) for ref in stored) >= CONTINUITY_THRESHOLD):
        stored.append(result["embedding"])
        # Bug fix: use [-5:] not [:5].
        # /api/spoof_check is called up to 8 times (liveness ×3, capture ×5).
        # [:5] kept only the first 5 embeddings, so capture-phase embeddings were
        # discarded and face-continuity in /api/enroll compared against stale liveness frames.
        # [-5:] keeps the 5 most-recent embeddings, ensuring continuity is checked
        # against the frames closest to the final enrollment capture.
        session["liveness_embeddings"] = stored[-5:]   # keep 5 most-recent embeddings

    if result.get("retry_capture"):
        _log(user_id, "spoof_check", "face_not_detected", "retry_capture=true")
        return jsonify({"is_real": False,
                        "retry_capture": True, "message": result["message"]})

    if result.get("system_failure"):
        # F-16 (docs/review/10-moire-frr-investigation.md §16-17): anti-spoof system
        # itself failed to run — not a spoof determination. Called up to 8x per
        # enrollment; without this split a user would see "spoof detected" that
        # many times for something retrying can't fix. _callSpoofCheckSafe() in
        # enrollment_flow.js already treats any non-2xx/429 status as a soft
        # network error (fail-open, no penalty to retry counters) — no frontend
        # change needed for that part.
        _log(user_id, "spoof_check", "system_failure",
             f"confidence={result['confidence']}")
        return jsonify({"is_real": False,
                        "message": "ระบบตรวจสอบใบหน้าขัดข้องชั่วคราว กรุณาลองใหม่อีกครั้ง หรือแจ้งเจ้าหน้าที่หากยังพบปัญหา"}), 503

    _log(user_id, "spoof_check",
         "real" if result["is_real"] else "spoof",
         f"confidence={result['confidence']} "
         f"liveness_count={len(session.get('liveness_embeddings', []))}")

    # ไม่ส่ง embedding กลับ client — ป้องกัน JS inspection/bypass
    # Pass/fail only: a numeric score would let a client tune a fake frame.
    return jsonify({
        "is_real":    result["is_real"],
        "message":    result.get("message", ""),
    })


# ─────────────────────────────────────────────────────────────────────────────
# Reset Liveness Session (เรียกตอน fullRestart เพื่อล้าง liveness embeddings)
# ─────────────────────────────────────────────────────────────────────────────

@student_bp.route("/api/reset-liveness", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("10 per minute")
@csrf_protect
def api_reset_liveness():
    """ล้าง session['liveness_embeddings'] และ spoof_check_acc — เรียกเมื่อ user เริ่มลงทะเบียนใหม่ตั้งแต่ Step 2"""
    session.pop("liveness_embeddings", None)
    session.pop("spoof_check_acc", None)
    session.pop("liveness_challenge", None)
    session.pop("liveness_verified_at", None)
    _log(session.get("user_id", ""), "reset_liveness", "cleared")
    return jsonify({"status": "cleared"})


# ─────────────────────────────────────────────────────────────────────────────
# Server-verified head-turn challenge (Step 4 liveness)
# ─────────────────────────────────────────────────────────────────────────────

@student_bp.route("/api/liveness/challenge", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("10 per minute")
@csrf_protect
def api_liveness_challenge():
    """Issue a random turn order bound to a one-time nonce; resets liveness state."""
    from app.services.liveness_challenge import new_challenge, CHALLENGE_TTL_S

    challenge = new_challenge()
    session["liveness_challenge"] = challenge
    session.pop("liveness_embeddings", None)
    session.pop("liveness_verified_at", None)
    _log(session["user_id"], "liveness_challenge", "issued", f"actions={challenge['actions']}")
    return jsonify({"nonce": challenge["nonce"], "actions": challenge["actions"],
                    "expires_in": CHALLENGE_TTL_S})


@student_bp.route("/api/liveness/verify", methods=["POST"])
@login_required
@role_required("student")
@_limiter.limit("10 per minute")
@csrf_protect
def api_liveness_verify():
    """Check the frames of a completed challenge. One attempt per challenge.

    Body: {nonce, before, action_frames: [one per action], after} (JPEG data URLs).
    On success the before/after embeddings become the continuity reference used
    by /api/enroll.
    """
    from app.services.face_service import server_validate_frame, extract_embedding
    from app.services.liveness_challenge import verify, decode_frame

    user_id   = session["user_id"]
    data      = request.get_json(silent=True) or {}
    challenge = session.pop("liveness_challenge", None)  # consumed even on failure
    retry_msg = "ตรวจท่าทางไม่ผ่าน — กรุณาทำใหม่ตามคำสั่ง"

    action_frames = data.get("action_frames")
    if not isinstance(action_frames, list) or not 1 <= len(action_frames) <= 4:
        _log(user_id, "liveness_verify", "fail", "reason=bad_request")
        return jsonify({"passed": False, "message": retry_msg}), 400
    frames = [data.get("before")] + action_frames + [data.get("after")]
    if not all(isinstance(f, str) and f for f in frames):
        _log(user_id, "liveness_verify", "fail", "reason=bad_request")
        return jsonify({"passed": False, "message": retry_msg}), 400
    for idx, frame in enumerate(frames):
        v = server_validate_frame(frame)
        if not v["valid"]:
            _log(user_id, "liveness_verify", "fail", f"reason=frame_invalid frame={idx} detail={v['reason']}")
            return jsonify({"passed": False, "message": retry_msg}), 400

    try:
        decoded = [decode_frame(f) for f in frames]
        result = verify(challenge, data.get("nonce"), decoded[0], decoded[1:-1], decoded[-1])
    except Exception as e:
        _log(user_id, "liveness_verify", "error", f"{type(e).__name__}: {str(e)[:80]}")
        return jsonify({"passed": False,
                        "message": "ระบบตรวจสอบใบหน้าขัดข้องชั่วคราว กรุณาลองใหม่อีกครั้ง"}), 503

    _log(user_id, "liveness_verify", "pass" if result["passed"] else "fail",
         f"reason={result['reason']} yaws={result['yaws']} rolls={result['rolls']} scores={result['scores']}")
    if not result["passed"]:
        return jsonify({"passed": False, "message": retry_msg}), 400

    # Continuity references in the same pipeline /api/enroll uses.
    refs = []
    for frame in (frames[0], frames[-1]):
        try:
            refs.append(extract_embedding(frame))
        except Exception:
            pass
    if not refs:
        _log(user_id, "liveness_verify", "fail", "reason=reference_embedding_failed")
        return jsonify({"passed": False, "message": retry_msg}), 400
    session["liveness_embeddings"]  = refs
    session["liveness_verified_at"] = time.time()
    return jsonify({"passed": True})


# ─── PDPA: Consent Withdrawal ─────────────────────────────────────────────────

@student_bp.route("/api/withdraw-consent", methods=["POST"])
@login_required
@role_required("student")
@csrf_protect
def api_withdraw_consent():
    """
    PDPA Right to Withdraw.
    Order of operations (MUST be strict):
      1. Insert consent_given=False into consent_logs (audit trail — always first)
      2. Hard-delete sensitive biometric columns (fail LOUD if this fails)
      3. Clear session state
      4. Remove the stored profile photo (retryable if storage is unavailable)
      5. Audit log event_type=consent_withdrawn_data_deleted
    consent_logs rows are NEVER deleted — they are the audit trail.
    """
    from app.services.security_service import log_audit_event
    user_id = session["user_id"]

    # ── 1. Record withdrawal in consent_logs (audit trail) ───────────────────
    try:
        supabase_admin.table("consent_logs").insert({
            "user_id":         user_id,
            "consent_type":    "biometric_enrollment",
            "consent_given":   False,
            "consent_version": "1.1",
            "ip_address":      _safe_ip(),
            "user_agent":      request.headers.get("User-Agent", "")[:500],
        }).execute()
    except Exception as e:
        _log(user_id, "withdraw_consent", "consent_log_error", str(e)[:80])
        return jsonify({"status": "error", "message": "ไม่สามารถบันทึกการถอนความยินยอม"}), 500

    # ── 2. Hard delete sensitive biometric columns ───────────────────────────
    # CRITICAL: if this fails after consent is withdrawn = PDPA violation.
    # Must fail loud — no silent fallthrough.
    try:
        supabase_admin.table("student_biometrics").update({
            "face_embeddings":   None,
            "baseline_ear":      None,
            "baseline_ear_metric": None,
            "face_image_url":    None,
            "integrity_hash":    None,
            "consent_given":     False,
            "enrollment_attempts": 0,
            "enrolled_at":       None,
        }).eq("user_id", user_id).execute()
    except Exception as e:
        current_app.logger.error(
            f"CRITICAL: Failed to delete biometrics after consent withdrawal "
            f"user={user_id} error={e}"
        )
        _log(user_id, "withdraw_consent", "biometrics_delete_failed", str(e)[:80])
        return jsonify({
            "status":  "error",
            "message": "ไม่สามารถลบข้อมูลได้ กรุณาติดต่อผู้ดูแลระบบ",
        }), 500

    # ── 2b. v2 face enrollment (face_enrollments + templates, cascade) ───────
    # A missing table only means the v2 migration was never applied: nothing to delete.
    try:
        from app.services import face_store
        face_store.delete_enrollment(supabase_admin, user_id)
    except Exception as e:
        if not any(m in str(e) for m in ("42P01", "PGRST205", "does not exist", "Could not find the table")):
            current_app.logger.error(f"CRITICAL: Failed to delete v2 face enrollment user={user_id} error={type(e).__name__}")
            _log(user_id, "withdraw_consent", "v2_delete_failed", type(e).__name__)
            return jsonify({"status": "error", "message": "ไม่สามารถลบข้อมูลได้ กรุณาติดต่อผู้ดูแลระบบ"}), 500

    # ── 3. Clear session state ────────────────────────────────────────────────
    session.pop("consent_given_at",    None)
    session.pop("consent_ip",          None)
    session.pop("liveness_embeddings", None)
    session.pop("enroll_retry", None)
    session.pop("spoof_check_acc", None)
    session.pop("consent_id", None)
    session.pop("enroll_v2_challenge", None)
    _log(user_id, "withdraw_consent", "biometrics_deleted")

    # Both enrollment upload paths use this server-derived key. Remove it even
    # when face_image_url was already cleared, so failed cleanup can be retried
    # and orphaned uploads are covered. Never accept a deletion path from input.
    try:
        supabase_admin.storage.from_("face-images").remove([f"{user_id}.jpg", f"v2/{user_id}.jpg"])
    except Exception as error:
        _log(user_id, "withdraw_consent", "photo_delete_failed", type(error).__name__)
        return jsonify({
            "status": "error",
            "consent_withdrawn": True,
            "photo_cleanup_pending": True,
            "message": "ถอนความยินยอมแล้ว แต่ยังลบรูปไม่สำเร็จ กรุณาลองอีกครั้งหรือติดต่อผู้ดูแลระบบ",
        }), 503

    # ── 5. Audit log (non-fatal — consent + deletion already completed) ──────
    try:
        log_audit_event(
            supabase_admin,
            actor_id=user_id,
            actor_role="student",
            event_type="consent_withdrawn_data_deleted",
            target_id=user_id,
            old_value="biometrics_existed",
            new_value="biometrics_deleted",
        )
    except Exception:
        pass

    return jsonify({
        "status":  "ok",
        "message": "ถอนความยินยอมและลบข้อมูลชีวมิติเรียบร้อยแล้ว",
        "deleted": ["face_embeddings", "baseline_ear", "face_image_url", "integrity_hash", "face_photo",
                    "face_enrollments", "face_templates"],
    })
