import logging
import re
from datetime import date, datetime, timezone, timedelta
from flask import (Blueprint, render_template, request, redirect,
                   url_for, flash, session, jsonify, Response, abort, current_app)
from app.routes.auth import login_required, role_required
from app import supabase_admin
from app import limiter as _limiter
from app.services import attendance_export, class_open, class_plan, class_push
from app.services.security_service import log_audit_event, csrf_protect, csrf_protect_form
from concurrent.futures import ThreadPoolExecutor
from app.services.request_performance import ContextPool

# Reads that do not depend on each other run side by side: each Supabase query is
# ~120-180 ms from here (ap-south-1), and these pages made them one after another
# (dashboard 4 = 0.5-0.7 s, session page 5 = 0.8-1.0 s; measured 2026-11-07).
_reads = ContextPool(ThreadPoolExecutor(max_workers=8, thread_name_prefix="teacher-read"))

teacher_bp = Blueprint("teacher", __name__)
_log = logging.getLogger("smartcheck.teacher")


# ─── Session History ──────────────────────────────────────────

@teacher_bp.route("/history")
@login_required
@role_required("teacher")
def history():
    teacher_id  = session["user_id"]
    course_filter = request.args.get("course_id", "")
    date_from     = _valid_date(request.args.get("date_from", ""))
    date_to       = _valid_date(request.args.get("date_to", ""))

    courses = (
        supabase_admin.table("courses")
        .select("id, code, name, section, term_id")
        .eq("teacher_id", teacher_id)
        .eq("is_active", True)
        .order("code")
        .execute()
        .data or []
    )
    # Every term's courses, grouped under the term, newest first (2026-12-02): a
    # course copied into a new term no longer looks like the old one.
    terms = (supabase_admin.table("terms").select("id, name, start_date")
             .order("start_date", desc=True).execute().data or [])
    names = {t["id"]: t["name"] for t in terms}
    course_groups = [{"name": t["name"], "courses": [c for c in courses if c.get("term_id") == t["id"]]}
                     for t in terms]
    loose = [c for c in courses if c.get("term_id") not in names]
    course_groups = [g for g in course_groups if g["courses"]] + (
        [{"name": "ยังไม่ผูกเทอม", "courses": loose}] if loose else [])
    for c in courses:
        c["term_name"] = names.get(c.get("term_id"), "")

    course_ids = [c["id"] for c in courses] or ["00000000-0000-0000-0000-000000000000"]
    # A course_id from the query string is only a filter over the teacher's own
    # courses; any other id is dropped rather than queried.
    if course_filter and course_filter not in course_ids:
        flash("ไม่มีสิทธิ์ดูประวัติของวิชานี้", "warning")
        course_filter = ""

    # Every session of the teacher's courses is sent once; the course and date filters only
    # show or hide rows in the browser. "shown" is the first paint for the filter in the URL.
    sessions_data = attendance_export.read_all(lambda: (
        supabase_admin.table("sessions")
        .select("*, courses(code, name, section)")
        .in_("course_id", course_ids)
        .order("start_time", desc=True)
    ))

    # Attendance count per session, in chunks of ids (a long in.() list overflows the URL).
    att_map = {}
    session_ids = [s["id"] for s in sessions_data]
    for i in range(0, len(session_ids), 100):
        chunk = session_ids[i:i + 100]
        for a in attendance_export.read_all(lambda: (
            supabase_admin.table("attendance").select("session_id")
            .in_("session_id", chunk)
            .in_("status", ["present", "late", "manual"])
        )):
            att_map[a["session_id"]] = att_map.get(a["session_id"], 0) + 1

    bkk = timezone(timedelta(hours=7))
    for s in sessions_data:
        s["present_count"] = att_map.get(s["id"], 0)
        try:
            s["day"] = datetime.fromisoformat(s.get("start_time")).astimezone(bkk).date().isoformat()
        except (TypeError, ValueError):
            s["day"] = ""
        s["shown"] = ((not course_filter or s["course_id"] == course_filter)
                      and (not date_from or s["day"] >= date_from)
                      and (not date_to or s["day"] <= date_to))

    return render_template(
        "teacher/history.html",
        courses=courses,
        course_groups=course_groups,
        sessions=sessions_data,
        shown_count=sum(1 for s in sessions_data if s["shown"]),
        course_filter=course_filter,
        date_from=date_from,
        date_to=date_to,
    )


# Below this a student may not sit the exam; one rule for the teacher and student pages.
from app.services.attendance_summary import MIN_ATTENDANCE_PCT   # noqa: E402


@teacher_bp.route("/status")
@teacher_bp.route("/course/<course_id>/status")
@login_required
@role_required("teacher")
def class_status(course_id=None):
    """Whole-term attendance of one course: a dot per student per class date.

    ?term=<id> looks back at a past term (2026-12-02); a course link opens in the
    course's own term. Otherwise the current term."""
    from app.services import academic
    today = datetime.now(attendance_export.TZ).date()
    started = academic.started_terms(supabase_admin, today)
    for t in started:
        t["finished"] = academic.term_finished(t, today)
    mine = (supabase_admin.table("courses")
            .select("id, code, name, section, semester, term_id")
            .eq("teacher_id", session["user_id"]).eq("is_active", True)
            .order("code").execute().data or [])
    wanted = request.args.get("term") or next(
        (c.get("term_id") for c in mine if c["id"] == course_id), None)
    term = next((t for t in started if t["id"] == wanted), None) or (started[0] if started else None)
    past = bool(started) and term["id"] != started[0]["id"]
    courses = [c for c in mine if academic.in_term(c, term, strict=past)]
    course = next((c for c in courses if c["id"] == course_id), None)
    if course_id and not course:
        flash("ไม่มีสิทธิ์ดูวิชานี้", "warning")
        return redirect(url_for("teacher.class_status"))
    course = course or (courses[0] if courses else None)
    terms = [term] if term else []
    if not course or not terms:
        return render_template("teacher/class_status.html", courses=courses, course=course,
                               term=terms[0] if terms else None, dates=[], students=[],
                               terms=started)

    dates, by_date, students = attendance_export.collect_codes(
        supabase_admin, course["id"], terms[0], today)
    # Each class date is one of three kinds, so the page can play down the ones that
    # carry no attendance yet instead of drawing them as loudly as a real result:
    #   held    – a class happened (or is happening); its cells are real statuses
    #   future  – not yet; nothing to show
    #   noclass – a scheduled day with no session (holiday, or server was down)
    columns = []
    last_held = -1
    for i, d in enumerate(dates):
        sid = (by_date.get(d) or {}).get("id")
        kind = "future" if d > today else ("held" if sid else "noclass")
        if kind == "held":
            last_held = i
        columns.append({"date": d, "session_id": sid, "today": d == today, "kind": kind})

    held_classes = sum(1 for c in columns if c["kind"] == "held")
    remaining = sum(1 for c in columns if c["kind"] == "future")   # classes still to come
    # Denominator for the 80% rule: classes held plus the ones still to come.
    total_rule = held_classes + remaining
    for s in students:
        counts = {code: s["codes"].count(code) for code in ("present", "late", "absent", "excused")}
        held = sum(counts.values())
        # Leave (ลา) counts as attended.
        attended = counts["present"] + counts["late"] + counts["excused"]
        s.update(counts, held=held, pct=round(100 * attended / held) if held else None)
        # Flag only when the student can no longer reach the bar even by attending
        # every remaining class — so early in the term nobody is falsely in the red.
        best_case = attended + remaining
        s["at_risk"] = total_rule > 0 and 100 * best_case / total_rule < MIN_ATTENDANCE_PCT
    return render_template("teacher/class_status.html", courses=courses, course=course,
                           term=terms[0], dates=columns, students=students, terms=started,
                           held_classes=held_classes, min_pct=MIN_ATTENDANCE_PCT,
                           last_held=last_held, at_risk=sum(1 for s in students if s["at_risk"]))


def _valid_date(text):
    """YYYY-MM-DD from a query string, or "" (a malformed value used to reach the DB)."""
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return ""


# ─── Dashboard ────────────────────────────────────────────────

@teacher_bp.route("/dashboard")
@login_required
@role_required("teacher")
def dashboard():
    teacher_id = session["user_id"]

    import datetime as _datetime_mod
    _TH = _datetime_mod.timezone(_datetime_mod.timedelta(hours=7))
    _today_th = _datetime_mod.datetime.now(_TH).date()

    # All four reads at once. The session reads are joined to the teacher's active
    # courses, so they no longer wait for the course list (2 round trips -> 1, 2026-11-10).
    beacons_read = _reads.submit(lambda: (
        supabase_admin.table("beacons")
        .select("id, room_name, uuid")
        .eq("is_active", True)
        .order("room_name")
        .execute()
        .data or []
    ))
    courses_read = _reads.submit(lambda: (
        supabase_admin.table("courses")
        .select("*")
        .eq("teacher_id", teacher_id)
        .eq("is_active", True)
        .order("code")
        .execute()
        .data or []
    ))
    # sessions ล่าสุด
    recent_read = _reads.submit(lambda: (
        supabase_admin.table("sessions")
        .select("*, courses!inner(code, name, teacher_id, is_active), beacons(room_name)")   # the room column
        .eq("courses.teacher_id", teacher_id)
        .eq("courses.is_active", True)
        .order("start_time", desc=True)
        .limit(30)
        .execute()
        .data or []
    ))
    today_read = _reads.submit(lambda: (
        supabase_admin.table("sessions")
        .select("*, courses!inner(id, code, name, teacher_id, is_active), beacons(room_name)")
        .eq("courses.teacher_id", teacher_id)
        .eq("courses.is_active", True)
        .gte("start_time", f"{_today_th}T00:00:00+07:00")
        .lte("start_time", f"{_today_th}T23:59:59+07:00")
        .order("start_time")
        .execute()
        .data or []
    ))
    courses = courses_read.result()
    recent_sessions = recent_read.result()
    beacons = beacons_read.result()

    # แปลง start_time เป็นวันที่ไทย (UTC+7) เพื่อใช้จัดกลุ่มใน template
    from datetime import datetime, timedelta as _td
    _TH_OFFSET = _td(hours=7)
    for s in recent_sessions:
        raw = s.get("start_time", "")
        if raw:
            try:
                utc_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                s["thai_date"] = (utc_dt + _TH_OFFSET).date().isoformat()
            except Exception:
                s["thai_date"] = raw[:10]
        else:
            s["thai_date"] = ""

    today_sessions = today_read.result()

    now = _now()
    config = current_app.config
    for s in today_sessions:
        s["on_time_until"] = _iso(class_open.on_time_until(s, config))
        s["can_open"] = class_open.teacher_mode(config) and class_open.open_refusal(s, now, config) is None
        s["opens_from"] = _iso(class_open.opens_from(s, config)) if s.get("start_time") else None

    # Every class still to come this term, so a teacher away on duty can mark it ahead.
    try:
        from app.services import academic
        upcoming = class_plan.upcoming(supabase_admin, courses, academic.current_term(supabase_admin),
                                       _today_th)
    except Exception as e:
        logging.getLogger("smartcheck.teacher").warning("[DASHBOARD] upcoming read failed: %s", type(e).__name__)
        upcoming = None

    return render_template(
        "teacher/dashboard.html",
        open_mode_teacher=class_open.teacher_mode(config),
        on_time_default=config["CLASS_ON_TIME_MINUTES"],
        on_time_max=config["CLASS_ON_TIME_MAX_MINUTES"],
        courses=courses,
        recent_sessions=recent_sessions,
        beacons=beacons,
        today_str=_today_th.isoformat(),   # Bangkok date, same as today_sessions
        today_sessions=today_sessions,
        upcoming=upcoming,
    )


# ─── Session View ─────────────────────────────────────────────

@teacher_bp.route("/session/<session_id>")
@login_required
@role_required("teacher")
def session_view(session_id):
    teacher_id = session["user_id"]

    # The attendance and roster reads start with the session read instead of after it
    # (one round trip less, 2026-11-10). Nothing from them is used until the session
    # is known to belong to this teacher.
    attendance_read = _reads.submit(lambda: (
        supabase_admin.table("attendance")
        .select("*, users!attendance_student_id_fkey(full_name, student_id)")
        .eq("session_id", session_id)
        .order("check_in_at")
        .execute()
        .data or []
    ))
    # นักศึกษาทั้งหมดในวิชานี้ (the course is found through the session)
    students_read = _reads.submit(lambda: (
        supabase_admin.table("course_enrollments")
        .select("*, users(id, full_name, student_id, is_active), courses!inner(sessions!inner(id))")
        .eq("courses.sessions.id", session_id)
        .execute()
        .data or []
    ))
    sess = (
        supabase_admin.table("sessions")
        .select("*, courses(id, code, name, teacher_id), beacons(room_name)")
        .eq("id", session_id)
        .maybe_single()
        .execute()
    )
    sess = sess.data if sess else None
    if not sess or not sess.get("courses") or sess["courses"]["teacher_id"] != teacher_id:
        for read in (attendance_read, students_read):
            read.cancel()
        flash("ไม่พบคาบนี้หรือไม่มีสิทธิ์", "danger")
        return redirect(url_for("teacher.dashboard"))

    attendance = attendance_read.result()
    all_students = students_read.result()
    for row in all_students:
        row.pop("courses", None)   # join filter only

    # att_map: student_id → attendance row (สร้างใน Python เพื่อใช้ใน template)
    att_map = {a["student_id"]: a for a in attendance}
    all_students = order_roster(all_students, att_map, bool(sess.get("is_open")))
    sess["on_time_until"] = _iso(class_open.on_time_until(sess, current_app.config)) if sess.get("is_open") else None
    sess["ahead"] = class_plan.is_ahead(sess, _now())   # not started: statuses set now are set ahead
    locked, deadline = _edit_lock(sess.get("start_time"))
    sess["locked"] = locked
    # Shown from the term's last class day: "you may fix this until ...".
    sess["edit_deadline"] = deadline if deadline and not locked and         datetime.now(attendance_export.TZ).date() > deadline - timedelta(days=academic_grace()) else None

    return render_template(
        "teacher/session_view.html",
        sess=sess,
        attendance=attendance,
        all_students=all_students,
        att_map=att_map,
        counts=live_counts(attendance, len(all_students)),
        photos=_enrollment_photos([s["student_id"] for s in all_students]),
    )


CHECKED_STATUSES = ("present", "late", "manual")
# Statuses a teacher can set, with their Thai names (excused = ลา, counts as attended).
STATUS_NAMES = {"present": "มาเรียน", "late": "มาสาย", "absent": "ขาดเรียน",
                "manual": "แก้โดยอาจารย์", "excused": "ลา"}


def order_roster(enrollments, att_map, is_open):
    """By name; while the class is open, the students not checked in yet come first."""
    by_name = sorted(enrollments, key=lambda e: ((e.get("users") or {}).get("full_name") or ""))
    if not is_open:
        return by_name
    return sorted(by_name, key=lambda e: e.get("student_id") in att_map)   # stable: keeps name order


def live_counts(attendance, total):
    """Head-count for the teacher's live view. "rest" is not checked in yet while the
    class is open, and absent once it has closed (the template words it). Students
    on leave (excused) are neither checked in nor in "rest"."""
    checked = [a for a in attendance if a.get("status") in CHECKED_STATUSES]
    late = sum(1 for a in checked if a.get("status") == "late")
    excused = sum(1 for a in attendance if a.get("status") == "excused")
    return {"total": total, "checked": len(checked), "late": late, "excused": excused,
            "present": len(checked) - late, "rest": max(0, total - len(checked) - excused)}


@teacher_bp.route("/session/<session_id>/live.json")
# Own limit instead of the 200/hour default: the page polls every 10 s (360/hour),
# which hit 429 at request 201, about 33 minutes into a class (measured 2026-11-06).
@_limiter.limit("30 per minute")
@login_required
@role_required("teacher")
def session_live(session_id):
    """Counts and per-student status for the open-class view (polled; no page reload)."""
    # Polled every 10 s: both reads start with the ownership read instead of after it
    # (0.27 s -> one round trip, 2026-11-10). They are only used once the session is
    # known to belong to this teacher; the roster finds its course through the session.
    attendance_read = _reads.submit(lambda: (supabase_admin.table("attendance")
                                             .select("student_id, status, check_in_at, board_code, ble_rssi")
                                             .eq("session_id", session_id).execute().data or []))
    enrolled_read = _reads.submit(lambda: (supabase_admin.table("course_enrollments")
                                           .select("student_id, courses!inner(sessions!inner(id))")
                                           .eq("courses.sessions.id", session_id)
                                           .execute().data or []))
    sess = _owned_session(session_id, session["user_id"])
    if not sess:
        for read in (attendance_read, enrolled_read):
            read.cancel()
        return jsonify(ok=False, error="ไม่พบคาบนี้หรือไม่มีสิทธิ์"), 403
    attendance, enrolled = attendance_read.result(), enrolled_read.result()
    return jsonify(ok=True, is_open=bool(sess.get("is_open")),
                   counts=live_counts(attendance, len(enrolled)),
                   rows={a["student_id"]: {"status": a.get("status"), "check_in_at": a.get("check_in_at"),
                                           "board": board_label(a)}
                         for a in attendance})


def board_label(a):
    """'6601A · -62' (board and the signal strength the phone heard, Phase 26a), '6601A', or None."""
    board = a.get("board_code")
    if not board:
        return None
    return f"{board} · {a['ble_rssi']}" if a.get("ble_rssi") is not None else board


def _now():
    return datetime.now(timezone.utc)


def _iso(moment):
    return moment.astimezone(timezone.utc).isoformat() if moment else None


@teacher_bp.route("/session/<session_id>/open", methods=["POST"])
@login_required
@role_required("teacher")
@csrf_protect_form
def session_open(session_id):
    """The teacher opens the class; check-ins inside the chosen minutes are on time."""
    config = current_app.config
    if not class_open.teacher_mode(config):
        abort(404)
    teacher_id = session["user_id"]
    res = (supabase_admin.table("sessions").select("*, courses(code, name, teacher_id)")
           .eq("id", session_id).maybe_single().execute())
    sess = res.data if res else None
    if not sess or not sess.get("courses") or sess["courses"]["teacher_id"] != teacher_id:
        flash("ไม่พบคาบนี้หรือไม่มีสิทธิ์", "danger")
        return redirect(url_for("teacher.dashboard"))
    minutes = class_open.parse_minutes(request.form.get("minutes"), config)
    if minutes is None:
        flash(f"ใส่เวลาเช็คชื่อทันเวลาเป็นนาที 1–{config['CLASS_ON_TIME_MAX_MINUTES']}", "warning")
        return redirect(url_for("teacher.dashboard"))
    now = _now()
    refusal = class_open.open_refusal(sess, now, config)
    if refusal:
        flash(refusal, "warning")
        return redirect(url_for("teacher.dashboard"))
    opened = (supabase_admin.table("sessions")
              .update({"is_open": True, "opened_at": now.isoformat(), "opened_by": teacher_id,
                       "present_minutes": minutes})
              .eq("id", session_id).eq("is_open", False).is_("end_time", "null")
              .execute().data or [])
    if not opened:   # the scheduler opened or closed it meanwhile
        flash("คาบนี้เปิดอยู่แล้วหรือจบไปแล้ว", "warning")
        return redirect(url_for("teacher.dashboard"))
    log_audit_event(supabase_admin, teacher_id, "teacher", "session_override",
                    session_id=session_id, new_value="opened", metadata={"present_minutes": minutes})
    class_push.class_opened(session_id, now, minutes, config)
    until = (now + timedelta(minutes=minutes)).astimezone(timezone(timedelta(hours=7)))
    sent = " · ส่งแจ้งเตือนถึงนักศึกษาแล้ว" if class_push.enabled(config) else ""
    flash(f"เปิดคาบ {sess['courses']['code']} แล้ว — เช็คชื่อทันเวลาได้ถึง {until:%H:%M}{sent}", "success")
    # Land on the live head-count, which is what the teacher watches next.
    return redirect(url_for("teacher.session_view", session_id=session_id))


@teacher_bp.route("/session/<session_id>/close", methods=["POST"])
@login_required
@role_required("teacher")
@csrf_protect_form
def session_close(session_id):
    """The teacher ends the class early; students who have not checked in become absent.
    A closed class is not opened again (the teacher can still change statuses one by one)."""
    teacher_id = session["user_id"]
    sess = _owned_session(session_id, teacher_id)
    if not sess:
        flash("ไม่พบคาบนี้หรือไม่มีสิทธิ์", "danger")
        return redirect(url_for("teacher.dashboard"))
    now = _now()
    closed = (supabase_admin.table("sessions")
              .update({"is_open": False, "end_time": now.isoformat()})
              .eq("id", session_id).eq("is_open", True)
              .execute().data or [])
    if not closed:   # not open: never opened, or closed meanwhile
        flash("คาบนี้ไม่ได้เปิดอยู่", "warning")
        return redirect(url_for("teacher.session_view", session_id=session_id))
    log_audit_event(supabase_admin, teacher_id, "teacher", "session_override",
                    session_id=session_id, new_value="closed")
    flash(f"ปิดคาบ {sess['courses']['code']} แล้ว — คนที่ยังไม่เช็คชื่อนับเป็นขาด", "success")
    return redirect(url_for("teacher.session_view", session_id=session_id))


@teacher_bp.route("/course/<course_id>/ahead", methods=["POST"])
@login_required
@role_required("teacher")
@csrf_protect_form
def class_ahead(course_id):
    """Make a future class's session now, so its attendance can be set before the day."""
    teacher_id = session["user_id"]
    res = (supabase_admin.table("courses").select("id, code, name, teacher_id")
           .eq("id", course_id).maybe_single().execute())
    course = res.data if res else None
    sch = None
    if course and course["teacher_id"] == teacher_id:
        res = (supabase_admin.table("schedules").select("*").eq("id", request.form.get("schedule_id", ""))
               .eq("course_id", course_id).maybe_single().execute())
        sch = res.data if res else None
    try:
        day = date.fromisoformat(request.form.get("date", ""))
    except ValueError:
        day = None
    today = datetime.now(attendance_export.TZ).date()
    if not sch or not day or day <= today or day.weekday() != sch["day_of_week"]:
        flash("ไม่พบคาบนี้หรือไม่มีสิทธิ์", "danger")
        return redirect(url_for("teacher.dashboard"))
    beacons = (supabase_admin.table("beacons").select("id").eq("is_active", True)
               .limit(1).execute().data or [])
    session_id = class_plan.make_session(supabase_admin, course, sch, day,
                                         beacons[0]["id"] if beacons else None)
    if not session_id:
        flash("สร้างคาบล่วงหน้าไม่สำเร็จ ลองใหม่", "danger")
        return redirect(url_for("teacher.dashboard"))
    return redirect(url_for("teacher.session_view", session_id=session_id))


@teacher_bp.route("/session/<session_id>/mark-all", methods=["POST"])
@login_required
@role_required("teacher")
@csrf_protect_form
def mark_all_present(session_id):
    """Mark every student without a status as present, for a class that has not started
    (the teacher is away on duty). On the day the class then does not open by itself."""
    teacher_id = session["user_id"]
    res = (supabase_admin.table("sessions").select("*, courses(code, teacher_id)")
           .eq("id", session_id).maybe_single().execute())
    sess = res.data if res else None
    if not sess or not sess.get("courses") or sess["courses"]["teacher_id"] != teacher_id:
        flash("ไม่พบคาบนี้หรือไม่มีสิทธิ์", "danger")
        return redirect(url_for("teacher.dashboard"))
    if not class_plan.is_ahead(sess, _now()):
        flash("บันทึกทุกคนล่วงหน้าได้เฉพาะคาบที่ยังไม่เริ่ม", "warning")
        return redirect(url_for("teacher.session_view", session_id=session_id))
    reason = request.form.get("reason", "").strip()[:200]
    enrolled = attendance_export.read_all(lambda: supabase_admin.table("course_enrollments")
                                          .select("student_id").eq("course_id", sess["course_id"]).order("id"))
    has = {a["student_id"] for a in attendance_export.read_all(
        lambda: supabase_admin.table("attendance").select("student_id").eq("session_id", session_id).order("id"))}
    now = _now().isoformat()
    rows = [{"session_id": session_id, "student_id": e["student_id"], "status": "present",
             "override_by": teacher_id, "override_reason": reason, "override_at": now,
             "check_in_at": now, "ble_pass": False, "liveness_pass": False, "face_pass": False}
            for e in enrolled if e["student_id"] not in has]
    if rows:
        supabase_admin.table("attendance").insert(rows).execute()
    log_audit_event(supabase_admin, actor_id=teacher_id, actor_role="teacher", event_type="teacher_override",
                    session_id=session_id, new_value="present (whole class, ahead)",
                    metadata={"reason": reason, "students": len(rows)})
    flash(f"บันทึกว่ามาเรียนแล้ว {len(rows)} คน — วันนั้นคาบนี้จะไม่เปิดเองและไม่ส่งแจ้งเตือน", "success")
    return redirect(url_for("teacher.session_view", session_id=session_id))


def _edit_lock(start_time):
    """(locked, deadline) for a class: a finished term's classes are locked
    EDIT_GRACE_DAYS after its last class day (2026-12-02)."""
    from app.services import academic
    try:
        day = datetime.fromisoformat(str(start_time)).astimezone(attendance_export.TZ).date()
    except (TypeError, ValueError):
        return False, None
    try:
        terms = (supabase_admin.table("terms").select("id, name, start_date, weeks")
                 .execute().data or [])
    except Exception as e:
        # The class page must still open; the lock is skipped and logged.
        _log.warning("[EDIT_LOCK] terms read failed: %s", type(e).__name__)
        return False, None
    deadline = academic.edit_deadline(day, terms)
    today = datetime.now(attendance_export.TZ).date()
    return bool(deadline and today > deadline), deadline


def academic_grace():
    from app.services import academic
    return academic.EDIT_GRACE_DAYS


LOCKED_MSG = "เทอมนี้จบเกิน 14 วันแล้ว แก้การเช็คชื่อไม่ได้ ติดต่อแอดมินถ้าจำเป็น"


def _owned_session(session_id, teacher_id):
    """The session row if this teacher owns its course, else None."""
    res = (supabase_admin.table("sessions")
           .select("id, title, is_open, course_id, start_time, courses(code, name, teacher_id), beacons(room_name)")
           .eq("id", session_id).maybe_single().execute())
    sess = res.data if res else None
    if not sess or not sess.get("courses") or sess["courses"]["teacher_id"] != teacher_id:
        return None
    return sess


def _checkin_url(session_id, code):
    from urllib.parse import quote
    base = (current_app.config.get("PUBLIC_BASE_URL") or request.host_url).rstrip("/")
    return f"{base}/student/checkin?session_id={quote(session_id)}&via=code&c={code}"


@teacher_bp.route("/session/<session_id>/code")
@login_required
@role_required("teacher")
def session_code_screen(session_id):
    """Full-screen room code + QR for students who cannot use BLE or LINE."""
    if not current_app.config.get("CHECKIN_SESSION_CODE"):
        abort(404)
    sess = _owned_session(session_id, session["user_id"])
    if not sess:
        flash("ไม่พบคาบนี้หรือไม่มีสิทธิ์", "danger")
        return redirect(url_for("teacher.dashboard"))
    return render_template("teacher/session_code.html", sess=sess)


@teacher_bp.route("/session/<session_id>/code.json")
# Own limit, like live.json: the code screen asks every 30 s (120/hour), which with
# the teacher's other pages can pass the 200/hour default during one class.
@_limiter.limit("30 per minute")
@login_required
@role_required("teacher")
def session_code_json(session_id):
    if not current_app.config.get("CHECKIN_SESSION_CODE"):
        abort(404)
    sess = _owned_session(session_id, session["user_id"])
    if not sess:
        return jsonify(ok=False, error="ไม่พบคาบนี้หรือไม่มีสิทธิ์"), 403
    if not sess.get("is_open"):
        return jsonify(ok=False, closed=True, error="คาบนี้ปิดการเช็คชื่อแล้ว")
    from app.services import session_code
    code, expires_in = session_code.current(current_app.config["PROXIMITY_RECEIPT_SECRET"], session_id)
    url = _checkin_url(session_id, code)
    response = jsonify(ok=True, code=code, expires_in=expires_in, qr_svg=session_code.qr_svg(url))
    response.headers["Cache-Control"] = "no-store"
    return response


PHOTO_URL_TTL_S = 600


def _enrollment_photos(student_ids):
    """student_id -> short-lived signed URL of the enrollment photo (private bucket).

    Lets the teacher compare the enrolled face with who is in the room. Only
    called after the course-ownership check; failures just hide the photos.
    """
    if not student_ids:
        return {}
    try:
        def v2_rows():   # v2 enrollments (face_enrollments.thumbnail_path); absent before the migration
            try:
                return (supabase_admin.table("face_enrollments").select("student_id, thumbnail_path")
                        .in_("student_id", student_ids).eq("status", "completed").execute().data or [])
            except Exception:
                return []
        v2_read = _reads.submit(v2_rows)   # alongside the legacy table
        rows = (supabase_admin.table("student_biometrics").select("user_id, face_image_url")
                .in_("user_id", student_ids).execute().data or [])
        owners = {r["face_image_url"]: r["user_id"] for r in rows if r.get("face_image_url")}
        owners.update({r["thumbnail_path"]: r["student_id"] for r in v2_read.result() if r.get("thumbnail_path")})
        if not owners:
            return {}
        signed = supabase_admin.storage.from_("face-images").create_signed_urls(
            list(owners), PHOTO_URL_TTL_S)
        return {owners[item["path"]]: item["signedURL"]
                for item in signed if not item.get("error") and item.get("path") in owners}
    except Exception:
        return {}


# ─── Manual Override ──────────────────────────────────────────

@teacher_bp.route("/session/<session_id>/override", methods=["POST"])
@login_required
@role_required("teacher")
@csrf_protect_form
def override_attendance(session_id):
    teacher_id   = session["user_id"]
    student_id   = request.form.get("student_id")
    new_status   = request.form.get("status")
    reason       = request.form.get("reason", "").strip()

    if new_status not in STATUS_NAMES:
        flash("สถานะไม่ถูกต้อง", "danger")
        return redirect(url_for("teacher.session_view", session_id=session_id))

    # ตรวจสอบสิทธิ์
    sess = (
        supabase_admin.table("sessions")
        .select("course_id, start_time, courses(teacher_id)")
        .eq("id", session_id)
        .maybe_single()
        .execute()
    )
    sess = sess.data if sess else None
    if not sess or not sess.get("courses") or sess["courses"]["teacher_id"] != teacher_id:
        flash("ไม่มีสิทธิ์", "danger")
        return redirect(url_for("teacher.dashboard"))
    if _edit_lock(sess.get("start_time"))[0]:
        flash(LOCKED_MSG, "warning")
        return redirect(url_for("teacher.session_view", session_id=session_id))

    # Owning the session is not enough: the student must belong to its course.
    enrolled = (
        supabase_admin.table("course_enrollments")
        .select("id")
        .eq("course_id", sess["course_id"])
        .eq("student_id", student_id)
        .limit(1)
        .execute()
        .data
    )
    if not enrolled:
        flash("นักศึกษาคนนี้ไม่ได้ลงทะเบียนในวิชานี้", "danger")
        return redirect(url_for("teacher.session_view", session_id=session_id))

    now = datetime.now(timezone.utc).isoformat()

    # upsert attendance row
    existing = (
        supabase_admin.table("attendance")
        .select("id, status")
        .eq("session_id", session_id)
        .eq("student_id", student_id)
        .maybe_single()
        .execute()
    )
    # maybe_single().execute() returns None (not an empty response) on 0 rows.
    existing = existing.data if existing else None

    if existing:
        supabase_admin.table("attendance").update({
            "status":          new_status,
            "override_by":     teacher_id,
            "override_reason": reason,
            "override_at":     now,
        }).eq("id", existing["id"]).execute()
    else:
        supabase_admin.table("attendance").insert({
            "session_id":      session_id,
            "student_id":      student_id,
            "status":          new_status,
            "override_by":     teacher_id,
            "override_reason": reason,
            "override_at":     now,
            "check_in_at":     now,
            "ble_pass":        False,
            "liveness_pass":   False,
            "face_pass":       False,
        }).execute()

    # Sprint 3B: audit log — every manual override is recorded permanently
    log_audit_event(
        supabase_admin,
        actor_id   = teacher_id,
        actor_role = "teacher",
        event_type = "teacher_override",
        target_id  = student_id,
        session_id = session_id,
        old_value  = existing["status"] if existing and isinstance(existing, dict) else None,
        new_value  = new_status,
        metadata   = {"reason": reason or ""},
    )

    flash(f"บันทึกสถานะ '{STATUS_NAMES[new_status]}' สำเร็จ", "success")
    return redirect(url_for("teacher.session_view", session_id=session_id))


# ─── Whole-term Excel export ──────────────────────────────────

@teacher_bp.route("/course/<course_id>/export")
@login_required
@role_required("teacher")
def export_course(course_id):
    """Every scheduled date of the current term for one of the teacher's courses."""
    course = (
        supabase_admin.table("courses")
        .select("id, code, name, section, teacher_id, term_id")
        .eq("id", course_id)
        .maybe_single()
        .execute()
    )
    course = course.data if course else None
    if not course or course.get("teacher_id") != session["user_id"]:
        flash("ไม่มีสิทธิ์", "danger")
        return redirect(url_for("teacher.dashboard"))

    # A course of an earlier term exports that term's dates (2026-12-02).
    from app.services import academic
    own = (supabase_admin.table("terms").select("id, name, start_date, weeks")
           .eq("id", course["term_id"]).execute().data or []) if course.get("term_id") else []
    term = own[0] if own else academic.current_term(supabase_admin)
    terms = [term] if term else []
    if not terms:
        flash("ยังไม่ได้ตั้งวันเปิดเทอม กรุณาแจ้งแอดมิน", "warning")
        return redirect(url_for("teacher.history", course_id=course_id))

    today = datetime.now(attendance_export.TZ).date()
    dates, students = attendance_export.collect(supabase_admin, course_id, terms[0], today)
    content = attendance_export.build_workbook(course, terms[0], dates, students)

    safe = lambda text: re.sub(r"[^A-Za-z0-9_-]+", "-", str(text or "")).strip("-") or "x"
    filename = (f"attendance_{safe(course.get('code'))}"
                f"{'_sec' + safe(course['section']) if course.get('section') else ''}"
                f"_{safe(terms[0]['name'])}.xlsx")
    return Response(
        content,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={filename}",
                 "Cache-Control": "no-store"},
    )


# ─── Enrollment Retry Reset ───────────────────────────────────

@teacher_bp.route("/api/reset-enrollment/<student_id>", methods=["POST"])
@login_required
@role_required("teacher")
@csrf_protect
def api_reset_enrollment(student_id):
    teacher_id = session["user_id"]

    # Verify the student is enrolled in at least one of this teacher's courses
    teacher_courses = (
        supabase_admin.table("courses")
        .select("id")
        .eq("teacher_id", teacher_id)
        .execute()
    )
    teacher_course_ids = [c["id"] for c in (teacher_courses.data or [])]
    if not teacher_course_ids:
        return jsonify({"status": "error", "message": "ไม่พบนักศึกษาในรายวิชาของคุณ"}), 403

    enroll_res = (
        supabase_admin.table("course_enrollments")
        .select("id")
        .eq("student_id", student_id)
        .in_("course_id", teacher_course_ids)
        .limit(1)
        .execute()
    )
    if not (enroll_res and enroll_res.data):
        return jsonify({"status": "error", "message": "ไม่พบนักศึกษาในรายวิชาของคุณ"}), 403

    try:
        supabase_admin.table("student_biometrics").update({
            "enrollment_attempts":     0,
            "last_enrollment_attempt": None,
        }).eq("user_id", student_id).execute()

        log_audit_event(
            supabase_admin,
            actor_id=teacher_id,
            actor_role="teacher",
            event_type="reset_enrollment_attempts",
            target_id=student_id,
            new_value="0",
        )
        return jsonify({"status": "ok", "message": "รีเซ็ตจำนวนครั้งลงทะเบียนสำเร็จ"})
    except Exception as e:
        _log.error("reset_enrollment_attempts failed: %s", type(e).__name__)
        return jsonify({"status": "error", "message": "รีเซ็ตไม่สำเร็จ กรุณาลองใหม่"}), 500
