import csv
import io
import logging
import re
import secrets
from flask import Blueprint, current_app, render_template, request, redirect, url_for, flash, session, jsonify, make_response
from app.routes.auth import login_required, revoke_sessions, role_required, unrevoke_sessions
from app import supabase_admin
from app.services.security_service import log_audit_event, csrf_protect, csrf_protect_form
from app.utils import friendly_error as _friendly_error

admin_bp = Blueprint("admin", __name__)
_log = logging.getLogger("smartcheck.admin")

# Reads that do not depend on each other run side by side: each Supabase query is a
# round trip of ~125 ms, and these pages made 2-5 of them one after another
# (sessions 0.52 s, course page 0.64 s; measured 2026-11-10).
from concurrent.futures import ThreadPoolExecutor   # noqa: E402
from app.services.request_performance import ContextPool   # noqa: E402
_reads = ContextPool(ThreadPoolExecutor(max_workers=8, thread_name_prefix="admin-page-read"))


# ─── Dashboard ────────────────────────────────────────────────

@admin_bp.route("/dashboard")
@login_required
@role_required("admin")
def dashboard():
    # Five independent reads side by side (one after another took ~0.6 s, 2026-11-07).
    from concurrent.futures import ThreadPoolExecutor
    from app.services.request_performance import ContextPool
    with ThreadPoolExecutor(max_workers=5, thread_name_prefix="admin-read") as raw:
        pool = ContextPool(raw)
        users = pool.submit(lambda: supabase_admin.table("users").select("id", count="exact").execute())
        students = pool.submit(lambda: supabase_admin.table("users").select("id", count="exact")
                               .eq("role", "student").execute())
        beacons = pool.submit(lambda: supabase_admin.table("beacons").select("id", count="exact").execute())
        enrolled = pool.submit(_enrolled_face_count)
        has_term = pool.submit(_has_term)
        stats = {
            "total_users": users.result().count or 0,
            "students": students.result().count or 0,
            "total_beacons": beacons.result().count or 0,
            "enrolled_biometrics": enrolled.result(),
            "has_term": has_term.result(),
        }
    from datetime import datetime, timedelta, timezone
    today = datetime.now(timezone(timedelta(hours=7))).date()
    return render_template("admin/dashboard.html", stats=stats, today=today)


def _has_term():
    """A term is set (the whole-term export needs it); True before the terms migration."""
    try:
        return bool(supabase_admin.table("terms").select("name").limit(1).execute().data)
    except Exception:
        return True   # table missing: do not nag about a feature that is not installed


def _enrolled_face_count():
    """Completed v2 face enrollments of the active model; legacy rows if the v2 table is absent."""
    from app.services import face_engine
    try:
        res = (supabase_admin.table("face_enrollments").select("id", count="exact")
               .eq("status", "completed").eq("model_version", face_engine.model_version()).execute())
        return res.count or 0
    except Exception:
        res = (supabase_admin.table("student_biometrics").select("*", count="exact")
               .not_.is_("face_embeddings", "null").execute())
        return res.count or 0


def _v2_enrollments(user_ids):
    """student_id -> face_enrollments row (status, model_version, thumbnail, dates); {} before the migration."""
    if not user_ids:
        return {}
    try:
        rows = (supabase_admin.table("face_enrollments")
                .select("student_id, model_version, status, thumbnail_path, completed_at")
                .in_("student_id", user_ids).execute().data or [])
        return {r["student_id"]: r for r in rows}
    except Exception:
        return {}


# ─── User List ────────────────────────────────────────────────

@admin_bp.route("/users")
@login_required
@role_required("admin")
def users():
    from app.services import academic
    role_filter = request.args.get("role", "")
    flt = academic.parse_filter(request.args)
    if role_filter == "admin":      # admins belong to no faculty; the page shows no filter
        flt = {"faculty": "", "major": "", "year": None}
    elif role_filter == "teacher":  # teachers have a major but no year
        flt["year"] = None
    catalog_read = _reads.submit(academic.catalog)
    # Every user is sent once; the role tabs and the faculty/major/year filter only show or
    # hide rows in the browser. "shown" is the first paint for the tab and filter in the URL,
    # so the page is right before (and without) JavaScript.
    users_data = (supabase_admin.table("users").select("*")
                  .order("created_at", desc=True).execute().data or [])
    faculties, majors_by_id = catalog_read.result()
    academic.apply_years(u for u in users_data if u.get("role") == "student")
    filtering = academic.is_active(flt)
    for u in users_data:
        u["academic"] = academic.label(u, majors_by_id)
        major_faculty = (majors_by_id.get(u.get("major_id")) or {}).get("faculty_id")
        if u.get("role") == "teacher" and not major_faculty:
            faculty = academic.teacher_faculty(u, faculties)
            if faculty:
                u["academic"] = faculty["code"]
        u["faculty_id"] = major_faculty or u.get("faculty_id") or ""
        u["shown"] = ((not role_filter or u.get("role") == role_filter)
                      and (not filtering or academic.matches(u, flt, majors_by_id)))
    return render_template("admin/users.html", users=users_data, role_filter=role_filter,
                           faculties=faculties, flt=flt, year_be=academic.academic_year(),
                           shown_count=sum(1 for u in users_data if u["shown"]))


def create_account(full_name, role, login, email=None, **fields):
    """Make the Supabase Auth account and the users row; returns the password given.

    Login is by student ID or teacher code. Supabase Auth still needs an email, so
    the account gets a placeholder nobody sees (2026-12-02). Raises on failure.
    """
    email = email or f"{login.lower()}@smartcheck.local"
    password = initial_password()
    auth_res = supabase_admin.auth.admin.create_user({
        "email": email, "password": password, "email_confirm": True,
    })
    uid = str(auth_res.user.id)
    try:
        supabase_admin.table("users").insert({
            "id":                   uid,
            "email":                email,
            "full_name":            full_name,
            "role":                 role,
            "must_change_password": True,   # A6: force change on first login
            **fields,
        }).execute()
    except Exception:
        # No login without a users row (2026-12-07): remove the Auth account just made.
        try:
            supabase_admin.auth.admin.delete_user(uid)
        except Exception:
            _log.warning("[ADMIN] could not remove orphan auth user %s", uid)
        raise
    if role == "student":
        supabase_admin.table("student_biometrics").insert({"user_id": uid}).execute()
    return password


def _name_key(name):
    """A name compared without case or extra spaces."""
    return " ".join((name or "").split()).lower()


def _same_names():
    """{name key: ["thanin.thongdee (อาจารย์)", ...]} of every student and teacher.

    Two people may really share a name, so a match is a warning, never a block
    (2026-12-02): it catches the admin adding the same person twice.
    """
    rows = (supabase_admin.table("users").select("full_name, role, student_id, teacher_code")
            .in_("role", ["student", "teacher"]).execute().data or [])
    found = {}
    for r in rows:
        who = r.get("student_id") or r.get("teacher_code") or "—"
        found.setdefault(_name_key(r.get("full_name")), []).append(
            f"{who} ({'อาจารย์' if r['role'] == 'teacher' else 'นักศึกษา'})")
    return found


def _taken(column):
    """Every student ID or teacher code in use (one campus: a small read)."""
    return {u.get(column) for u in (supabase_admin.table("users").select(column)
            .not_.is_(column, "null").execute().data or [])} - {None}


@admin_bp.route("/users/add", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def user_add():
    """Add one student or teacher (2026-12-02).

    Student: name, major and year level; the ID is the next free YY FF MM NNN, where
    YY is this academic year minus the year level plus one (year 4 in 2569 -> 66).
    Teacher: English name, faculty and an optional major; the code is firstname.lastname.
    """
    from app.services import academic
    back = _users_back()
    form = request.form
    role = form.get("role")
    full_name, name_error = academic.clean_name(form.get("full_name"))
    faculties, majors_by_id = academic.catalog()
    major = majors_by_id.get(form.get("major_id") or "")
    faculty = next((f for f in faculties if f["id"] == form.get("faculty_id")), None)
    fields = {"major_id": major["id"]} if major else {}
    error = None
    if role not in ("student", "teacher"):
        error = "เลือกนักศึกษาหรืออาจารย์"
    elif name_error:
        error = name_error
    elif role == "student" and not major:
        error = "กรุณาเลือกสาขา"
    elif role == "teacher" and not faculty:
        error = "กรุณาเลือกคณะ"
    elif role == "teacher" and major and major["faculty_id"] != faculty["id"]:
        error = "สาขาที่เลือกไม่อยู่ในคณะนี้"
    elif role == "student":
        year = form.get("year_level") or ""
        if not (year.isdigit() and int(year) in academic.YEARS):
            error = "ชั้นปีต้องเป็น 1–8"
        else:
            entry_be, error = academic.entry_year({"year_level": year}, academic.academic_year())
            if not error:
                fields["student_id"], error = academic.new_student_id(entry_be, major, _taken("student_id"))
        login = fields.get("student_id")
    else:
        # The code is firstname.lastname from the (English) name.
        fields["teacher_code"], error = academic.new_teacher_code(full_name, _taken("teacher_code"))
        fields["name_en"] = full_name
        fields["faculty_id"] = faculty["id"]
        login = fields.get("teacher_code")
    if error:
        flash(f"เพิ่มผู้ใช้ไม่สำเร็จ: {error}", "danger")
        return redirect(back)
    # Same full name already there: ask before making a second account (2026-12-02).
    same = _same_names().get(_name_key(full_name))
    if same and form.get("same_name_ok") != "1":
        return render_template("admin/confirm_same_name.html", full_name=full_name,
                               role=role, same=same, fields=form.to_dict(flat=False))
    try:
        password = create_account(full_name, role, login, **fields)
    except Exception as e:
        flash(f"เพิ่มผู้ใช้ไม่สำเร็จ: {_friendly_error(e)}", "danger")
        return redirect(back)
    _log.info("[ADMIN] user added role=%s login=%s by=%s", role, login, session["user_id"])
    return render_template("admin/import_result.html", added=True, error_rows=[], created_users=[{
        "full_name": full_name, "login": login, "role": role, "temp_password": password,
        "same_name": same,
    }])


@admin_bp.route("/users/<user_id>/academic", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def user_academic_update(user_id):
    """Admin sets a student's major (faculty follows) and year level, or a teacher's major."""
    from app.services import academic
    _, majors_by_id = academic.catalog()
    fields, error = academic.parse_update(request.form, majors_by_id)
    back = request.form.get("next") or url_for("admin.users")
    if not back.startswith("/admin/"):
        back = url_for("admin.users")
    if error:
        flash(error, "danger")
        return redirect(back)
    try:
        res = (supabase_admin.table("users").select("role").eq("id", user_id)
               .in_("role", ["student", "teacher"]).maybe_single().execute())
        target = res.data if res else None
        updated = []
        if target:
            if target["role"] == "teacher":
                fields["year_level"] = None      # a teacher has no year level
                if fields.get("major_id"):       # the faculty follows the major
                    fields["faculty_id"] = majors_by_id[fields["major_id"]]["faculty_id"]
            updated = (supabase_admin.table("users").update(fields)
                       .eq("id", user_id).eq("role", target["role"]).execute().data or [])
        if updated:
            # audit_logs.event_type has a fixed list; this is not a security event.
            _log.info("[ADMIN] academic update %s=%s by=%s %s", target["role"], user_id, session["user_id"], fields)
            flash(f"บันทึกข้อมูลของ {updated[0].get('full_name', '')} แล้ว", "success")
        else:
            flash("ไม่พบผู้ใช้นี้ (ตั้งสาขาได้เฉพาะนักศึกษาและอาจารย์)", "danger")
    except Exception as e:
        flash(f"บันทึกไม่สำเร็จ: {_friendly_error(e)}", "danger")
    return redirect(back)


def _users_back():
    """Where a user action returns to: the users page, keeping the role tab if given."""
    back = request.form.get("next") or url_for("admin.users")
    return back if back.startswith("/admin/users") else url_for("admin.users")


@admin_bp.route("/users/<user_id>/active", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def user_set_active(user_id):
    """Retire a student or teacher (is_active=false) or restore them. Retiring blocks
    login and drops them from the next account re-check, but keeps every record."""
    back = _users_back()
    if user_id == session["user_id"]:
        flash("เปลี่ยนสถานะบัญชีตัวเองไม่ได้", "danger")
        return redirect(back)
    active = request.form.get("active") == "1"
    res = (supabase_admin.table("users").select("role, full_name")
           .eq("id", user_id).maybe_single().execute())
    target = res.data if res else None
    if not target:
        flash("ไม่พบผู้ใช้", "danger")
        return redirect(back)
    if target["role"] == "admin":
        flash("ปลดผู้ดูแลระบบออกไม่ได้", "danger")
        return redirect(back)
    try:
        supabase_admin.table("users").update({"is_active": active}).eq("id", user_id).execute()
        (unrevoke_sessions if active else revoke_sessions)(user_id)   # retired: logged out at once
        log_audit_event(supabase_admin, actor_id=session["user_id"], actor_role="admin",
                        event_type="user_restored" if active else "user_retired", target_id=user_id)
        flash((f"คืนสถานะ {target['full_name']} แล้ว" if active
               else f"ปลด {target['full_name']} ออกแล้ว — เข้าระบบไม่ได้ แต่ประวัติยังอยู่ครบ"), "success")
    except Exception as e:
        flash(f"บันทึกไม่สำเร็จ: {_friendly_error(e)}", "danger")
    return redirect(back)


# Temporary passwords are read out or written down, so no look-alike characters
# (0/o, 1/l/i). 10 of 31 characters is about 50 bits; the account must change it
# at the next login.
_TEMP_PASSWORD_CHARS = "abcdefghjkmnpqrstuvwxyz23456789"


def temp_password(length=10):
    return "".join(secrets.choice(_TEMP_PASSWORD_CHARS) for _ in range(length))


def initial_password():
    """The password for a new or reset account: INITIAL_PASSWORD while testing, else random."""
    return current_app.config.get("INITIAL_PASSWORD") or temp_password()


@admin_bp.route("/users/<user_id>/reset-password", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def user_reset_password(user_id):
    """Give a student or teacher a temporary password (2026-12-02).

    Accounts have no real email, so there is no reset link: the admin hands the
    password over and the user must choose a new one at the next login.
    """
    back = _users_back()
    if user_id == session["user_id"]:
        flash("รีเซ็ตรหัสผ่านตัวเองไม่ได้ ใช้เมนูเปลี่ยนรหัสผ่านแทน", "danger")
        return redirect(back)
    res = (supabase_admin.table("users").select("role, full_name, student_id, teacher_code")
           .eq("id", user_id).maybe_single().execute())
    target = res.data if res else None
    if not target:
        flash("ไม่พบผู้ใช้", "danger")
        return redirect(back)
    if target["role"] not in ("student", "teacher"):
        flash("รีเซ็ตรหัสผ่านได้เฉพาะนักศึกษาและอาจารย์", "danger")
        return redirect(back)
    password = initial_password()
    try:
        supabase_admin.auth.admin.update_user_by_id(user_id, {"password": password})
        supabase_admin.table("users").update({"must_change_password": True}).eq("id", user_id).execute()
    except Exception as e:
        flash(f"รีเซ็ตรหัสผ่านไม่สำเร็จ: {_friendly_error(e)}", "danger")
        return redirect(back)
    # audit_logs.event_type has a fixed list; the app log keeps who did it.
    _log.info("[ADMIN] password reset user=%s by=%s", user_id, session["user_id"])
    # Shown once on this page (not flashed: flashes are stored in the session table).
    return render_template("admin/import_result.html", reset=True, error_rows=[], created_users=[{
        "full_name": target["full_name"],
        "login": target.get("student_id") or target.get("teacher_code") or "—",
        "role": target["role"],
        "temp_password": password,
    }])


@admin_bp.route("/users/<user_id>/delete", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def user_delete(user_id):
    """Permanently delete a user of any role (2026-12-09). Cannot be undone.

    The database removes what hangs on the row (migration 20261209_user_delete_fks):
    attendance, course enrolments, face data, consent, push devices and scan logs go with
    it; attendance the user corrected stays with override_by emptied; sessions they opened
    keep opened_by emptied. The Supabase Auth login is removed after the row, so the person
    cannot sign in and the ID/login can be given out again.
    Refused: yourself; the last active admin; a teacher who still teaches a course (change
    the course's teacher first, so students' attendance is kept); a teacher or admin unless
    the admin typed the name in the confirm box."""
    back = _users_back()
    if user_id == session["user_id"]:
        flash("ลบบัญชีตัวเองไม่ได้", "danger")
        return redirect(back)
    res = (supabase_admin.table("users").select("role, full_name, student_id")
           .eq("id", user_id).maybe_single().execute())
    target = res.data if res else None
    if not target:
        flash("ไม่พบผู้ใช้", "danger")
        return redirect(back)
    role, name = target["role"], target["full_name"] or ""
    if role in ("teacher", "admin") and request.form.get("confirm_name", "").strip() != name.strip():
        flash("ชื่อที่พิมพ์ไม่ตรง ยังไม่ได้ลบ", "danger")
        return redirect(back)
    if role == "admin":
        others = (supabase_admin.table("users").select("id").eq("role", "admin")
                  .eq("is_active", True).neq("id", user_id).limit(1).execute().data or [])
        if not others:
            flash("ลบผู้ดูแลคนสุดท้ายไม่ได้ ต้องมีผู้ดูแลที่ใช้งานอยู่อย่างน้อย 1 คน", "danger")
            return redirect(back)
    if role == "teacher":
        taught = (supabase_admin.table("courses").select("code, section")
                  .eq("teacher_id", user_id).execute().data or [])
        if taught:
            codes = ", ".join(sorted({c["code"] for c in taught}))
            flash(f"ลบ {name} ไม่ได้: ยังเป็นผู้สอนวิชา {codes} — เปลี่ยนผู้สอนในหน้ารายวิชาก่อน แล้วลบอีกครั้ง",
                  "danger")
            return redirect(back)
    audit = {"role": role, "student_id": target.get("student_id"), "full_name": name}
    try:
        supabase_admin.table("users").delete().eq("id", user_id).eq("role", role).execute()
    except Exception as e:
        # Nothing was removed, so no audit row (audit_logs only allows the listed event types).
        _log.warning("[ADMIN] delete of user %s (%s) failed: %s", user_id, role, str(e)[:200])
        flash(f"ลบไม่สำเร็จ: {_friendly_error(e)}", "danger")
        return redirect(back)
    revoke_sessions(user_id)   # a phone still logged in is sent to the sign-in page at once
    # Logged only once the row is really gone; the record keeps who was removed.
    log_audit_event(supabase_admin, actor_id=session["user_id"], actor_role="admin",
                    event_type="user_deleted", target_id=user_id, metadata=audit)
    try:
        supabase_admin.auth.admin.delete_user(user_id)
    except Exception:
        _log.warning("[ADMIN] user %s deleted but its Auth login could not be removed", user_id)
        flash(f"ลบ {name} แล้ว แต่ลบบัญชีเข้าสู่ระบบไม่สำเร็จ (เข้าระบบไม่ได้อยู่แล้ว "
              "แต่จะใช้รหัส/อีเมลเดิมสร้างบัญชีใหม่ไม่ได้)", "warning")
        return redirect(back)
    flash(f"ลบ {name} และข้อมูลทั้งหมดถาวรแล้ว", "success")
    return redirect(back)


# ─── Faculties and majors ─────────────────────────────────────

@admin_bp.route("/academic")
@login_required
@role_required("admin")
def academic_page():
    from app.services import academic
    faculties, _ = academic.catalog()
    students = (supabase_admin.table("users").select("major_id")
                .eq("role", "student").execute().data or [])
    counts = {}
    for s in students:
        if s.get("major_id"):
            counts[s["major_id"]] = counts.get(s["major_id"], 0) + 1
    return render_template("admin/academic.html", faculties=faculties, counts=counts,
                           unassigned=sum(1 for s in students if not s.get("major_id")))


def _academic_write(action, done_message):
    """Run one faculty/major write; flash the result and return to the page."""
    try:
        action()
        flash(done_message, "success")
    except Exception as e:
        text = str(e)
        if "23505" in text or "duplicate" in text.lower():
            flash("รหัสหรือเลขนี้มีอยู่แล้ว", "danger")
        elif "23503" in text or "foreign key" in text.lower():
            flash("ลบคณะไม่ได้ เพราะยังมีสาขาอยู่ — ลบสาขาก่อน", "danger")
        else:
            flash(f"บันทึกไม่สำเร็จ: {_friendly_error(e)}", "danger")
    return redirect(url_for("admin.academic_page"))


@admin_bp.route("/academic/faculties/add", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def faculty_add():
    from app.services import academic
    code, name, error = academic.parse_code_name(request.form)
    number, number_error = academic.parse_number(request.form)
    if error or number_error:
        flash(error or number_error, "danger")
        return redirect(url_for("admin.academic_page"))
    if number is None:   # blank: the next free number
        number = academic.next_number(academic.catalog()[0])
    return _academic_write(lambda: supabase_admin.table("faculties").insert(
        {"code": code, "name": name, "number": number}).execute(), f"เพิ่มคณะ {code} แล้ว")


@admin_bp.route("/academic/faculties/<faculty_id>/edit", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def faculty_edit(faculty_id):
    from app.services import academic
    code, name, error = academic.parse_code_name(request.form)
    number, number_error = academic.parse_number(request.form)
    if error or number_error:
        flash(error or number_error, "danger")
        return redirect(url_for("admin.academic_page"))
    fields = {"code": code, "name": name}
    if number is not None:   # blank keeps the current number
        fields["number"] = number
    return _academic_write(lambda: supabase_admin.table("faculties").update(
        fields).eq("id", faculty_id).execute(), f"แก้คณะ {code} แล้ว")


@admin_bp.route("/academic/faculties/<faculty_id>/delete", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def faculty_delete(faculty_id):
    return _academic_write(lambda: supabase_admin.table("faculties").delete()
                           .eq("id", faculty_id).execute(), "ลบคณะแล้ว")


@admin_bp.route("/academic/majors/add", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def major_add():
    from app.services import academic
    code, name, error = academic.parse_code_name(request.form)
    number, number_error = academic.parse_number(request.form)
    faculty_id = request.form.get("faculty_id", "")
    if error or number_error or not faculty_id:
        flash(error or number_error or "กรุณาเลือกคณะ", "danger")
        return redirect(url_for("admin.academic_page"))
    if number is None:   # blank: the next free number inside this faculty
        faculty = next((f for f in academic.catalog()[0] if f["id"] == faculty_id), None)
        number = academic.next_number(faculty["majors"] if faculty else [])
    return _academic_write(lambda: supabase_admin.table("majors").insert(
        {"faculty_id": faculty_id, "code": code, "name": name, "number": number}).execute(),
        f"เพิ่มสาขา {code} แล้ว")


@admin_bp.route("/academic/majors/<major_id>/edit", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def major_edit(major_id):
    from app.services import academic
    code, name, error = academic.parse_code_name(request.form)
    number, number_error = academic.parse_number(request.form)
    if error or number_error:
        flash(error or number_error, "danger")
        return redirect(url_for("admin.academic_page"))
    fields = {"code": code, "name": name}
    if number is not None:   # blank keeps the current number
        fields["number"] = number
    return _academic_write(lambda: supabase_admin.table("majors").update(
        fields).eq("id", major_id).execute(), f"แก้สาขา {code} แล้ว")


@admin_bp.route("/academic/majors/<major_id>/delete", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def major_delete(major_id):
    # Students in this major go back to "no major" (on delete set null).
    return _academic_write(lambda: supabase_admin.table("majors").delete()
                           .eq("id", major_id).execute(), "ลบสาขาแล้ว")


@admin_bp.route("/academic/import", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def academic_import():
    """Set faculty/major/year of existing students from a CSV keyed by student_id."""
    from app.services import academic
    file = request.files.get("csv_file")
    if not file or not file.filename.lower().endswith(".csv"):
        flash("กรุณาอัปโหลดไฟล์ .csv", "danger")
        return redirect(url_for("admin.academic_page"))
    faculties, _ = academic.catalog()
    reader = csv.DictReader(io.StringIO(file.stream.read().decode("utf-8-sig")))
    updated, errors = 0, []
    for i, row in enumerate(reader, start=2):
        sid = (row.get("student_id") or "").strip()
        if not sid:
            errors.append(f"แถว {i}: ไม่มี student_id")
            continue
        fields, error = academic.csv_fields(row, faculties)
        if error:
            errors.append(f"แถว {i} ({sid}): {error}")
            continue
        if not fields:
            continue
        try:
            rows = (supabase_admin.table("users").update(fields)
                    .eq("student_id", sid).eq("role", "student").execute().data or [])
            if rows:
                updated += 1
            else:
                errors.append(f"แถว {i}: ไม่พบนักศึกษารหัส {sid}")
        except Exception as e:
            errors.append(f"แถว {i} ({sid}): {_friendly_error(e)}")
    flash(f"อัปเดตนักศึกษา {updated} คน", "success" if updated else "warning")
    for err in errors[:20]:
        flash(err, "danger")
    if len(errors) > 20:
        flash(f"…และอีก {len(errors) - 20} แถวที่มีปัญหา", "danger")
    return redirect(url_for("admin.academic_page"))


# ─── CSV Import ───────────────────────────────────────────────

@admin_bp.route("/import-csv", methods=["GET", "POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def import_csv():
    if request.method == "GET":
        return render_template("admin/import_csv.html")

    file = request.files.get("csv_file")
    if not file or not file.filename.endswith(".csv"):
        flash("กรุณาอัพโหลดไฟล์ .csv", "danger")
        return redirect(url_for("admin.import_csv"))

    success_count = 0
    error_rows = []
    created_users = []  # {full_name, login, role, temp_password}, shown once after the import

    stream = io.StringIO(file.stream.read().decode("utf-8-sig"))
    reader = csv.DictReader(stream)
    from app.services import academic
    faculties, majors_by_id = academic.catalog()
    # A student row without student_id gets a new nine-digit ID (YY FF MM NNN, 2026-12-01).
    taken = {u["student_id"] for u in (supabase_admin.table("users").select("student_id")
             .not_.is_("student_id", "null").execute().data or [])}
    # A teacher row gets a teacher code: firstname.lastname (2026-12-02).
    taken_codes = {u.get("teacher_code") for u in (supabase_admin.table("users").select("teacher_code")
                   .not_.is_("teacher_code", "null").execute().data or [])} - {None}
    year_be = academic.academic_year()
    # Names already in the system, and the ones this file adds: shown as a warning.
    names_seen = _same_names()

    for i, row in enumerate(reader, start=2):
        full_name, name_error = academic.clean_name(row.get("full_name"))
        raw_name = " ".join((row.get("full_name") or "").split())
        role = (row.get("role") or "student").strip().lower()
        student_id = (row.get("student_id") or "").strip() or None
        teacher_code = None
        where = f"แถว {i} ({raw_name})" if raw_name else f"แถว {i}"

        if name_error:
            error_rows.append(f"{where}: {name_error}")
            continue
        # The teacher code comes from the English name; an older file's name_en
        # column is still read.
        name_en = " ".join((row.get("name_en") or "").split()) or full_name

        if role not in ("student", "teacher"):
            role = "student"

        # Optional faculty / major / year_level columns; checked before the account
        # is created so a bad row creates nothing. A teacher may give a faculty alone.
        teacher_faculty = academic.find_faculty(faculties, row.get("faculty")) if role == "teacher" else None
        if role == "teacher" and not (row.get("major") or "").strip():
            academic_fields, error = {}, None
        else:
            academic_fields, error = academic.csv_fields(row, faculties)
        if error:
            error_rows.append(f"{where}: {error}")
            continue
        if role == "student":
            if not student_id:
                entry_be, error = academic.entry_year(row, year_be)
                if not error and not academic_fields.get("major_id"):
                    error = "ต้องใส่ faculty และ major เพื่อให้ระบบออกรหัสนักศึกษา"
                if not error:
                    student_id, error = academic.new_student_id(
                        entry_be, majors_by_id.get(academic_fields["major_id"]), taken)
                if error:
                    error_rows.append(f"{where}: {error}")
                    continue
                academic_fields.pop("year_level", None)   # the year comes from the ID
            else:
                # An ID already in the system or earlier in this file: stop before any
                # account is made (2026-12-07).
                if student_id in taken:
                    error_rows.append(f"{where}: รหัสนักศึกษา {student_id} มีในระบบแล้ว")
                    continue
                taken.add(student_id)
        else:
            student_id = None
            academic_fields.pop("year_level", None)
            error = None if teacher_faculty else "อาจารย์ต้องมี faculty"
            if not error:
                teacher_code, error = academic.new_teacher_code(name_en, taken_codes)
                academic_fields["faculty_id"] = teacher_faculty["id"]
            if error:
                error_rows.append(f"{where}: {error}")
                continue

        # Login is by student ID or teacher code. Supabase Auth still needs an
        # email, so the account gets a placeholder nobody sees (2026-12-02); an
        # email column in an old file is still used.
        login = student_id or teacher_code
        try:
            # An email column in an old file is still used as the hidden address.
            temp_password = create_account(
                full_name, role, login, email=(row.get("email") or "").strip() or None,
                student_id=student_id, teacher_code=teacher_code, name_en=name_en,
                **academic_fields)
            success_count += 1
            same = list(names_seen.get(_name_key(full_name), []))
            names_seen.setdefault(_name_key(full_name), []).append(
                f"{login} ({'อาจารย์' if role == 'teacher' else 'นักศึกษา'})")
            created_users.append({
                "full_name":     full_name,
                "login":         login,
                "role":          role,
                "temp_password": temp_password,
                "same_name":     same or None,
            })

        except Exception as e:
            error_rows.append(f"{where}: {_friendly_error(e)}")

    # ถ้ามีการสร้าง user สำเร็จ → แสดงหน้า password summary
    if created_users:
        return render_template(
            "admin/import_result.html",
            created_users=created_users,
            error_rows=error_rows,
        )

    for err in error_rows:
        flash(err, "danger")
    return redirect(url_for("admin.import_csv"))


# ─── Beacon Management ────────────────────────────────────────

@admin_bp.route("/beacons")
@login_required
@role_required("admin")
def beacons():
    from flask import current_app
    line_col = ", line_hwid" if current_app.config.get("LINE_BEACON_ENABLED") else ""
    beacons_data = (
        supabase_admin.table("beacons")
        .select("id, room_name, ble_room_code, is_active, ble_secret, rssi_min" + line_col)
        .order("room_name").execute().data or []
    )
    # Rows are embedded as JSON for the edit modal: never send the key itself.
    for b in beacons_data:
        b["has_ble_secret"] = bool(b.pop("ble_secret", None))
    from app.routes.api_checkin import RSSI_UNCERTAIN_DB
    return render_template("admin/beacons.html", beacons=beacons_data, rooms=board_rooms(beacons_data),
                           rssi_band=RSSI_UNCERTAIN_DB)


def one_board_per_room(boards):
    """One board per room name for the room pickers (2026-12-01: 6601 showed twice).

    A class keeps one beacon_id, but check-in accepts every active board with the
    same room name (room_boards.sibling), so which board of the room is stored does
    not matter. The board with the lowest code stands for the room.
    """
    rooms = {}
    for b in sorted(boards, key=lambda b: (b["room_name"], b.get("ble_room_code") or "")):
        rooms.setdefault(b["room_name"], b)
    return list(rooms.values())


def board_rooms(boards):
    """Boards grouped by room name, each room with a suggested code for its next board.

    The boards page shows one card per room and adds a board to a room from there
    (2026-12-01), so the room name is never typed again. "6601" with 6601A and 6601B
    suggests 6601C; a room with no lettered code yet suggests <room>A.
    """
    taken = {b.get("ble_room_code") for b in boards}
    rooms = {}
    for b in sorted(boards, key=lambda b: (b["room_name"], b.get("ble_room_code") or "")):
        rooms.setdefault(b["room_name"], []).append(b)
    result = []
    for name, members in rooms.items():
        stem = name.replace(" ", "")
        letters = [c[len(stem):] for c in (b.get("ble_room_code") or "" for b in members)
                   if c.startswith(stem) and len(c) == len(stem) + 1 and c[-1].isalpha()]
        start = (ord(max(letters).upper()) - ord("A") + 1) if letters else 0
        suggest = ""
        for i in range(start, 26):
            code = stem + chr(ord("A") + i)
            # A board code is printable ASCII (_board_fields): no suggestion for a Thai name.
            if len(code) <= 8 and code.isascii() and code not in taken:
                suggest = code
                break
        # Signal cut-off (Phase 27b): one value per room, on every board of it or (Phase 29)
        # on the measured board(s) only; rssi_boards is None when every board is measured.
        cut_boards = [b for b in members if b.get("rssi_min") is not None]
        result.append({"name": name, "boards": members, "next_code": suggest,
                       "rssi_min": max(b["rssi_min"] for b in cut_boards) if cut_boards else None,
                       "rssi_boards": ([b.get("ble_room_code") for b in cut_boards]
                                       if cut_boards and len(cut_boards) < len(members) else None)})
    return result


@admin_bp.route("/beacons/<beacon_id>/ble-secret", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def beacon_ble_secret(beacon_id):
    """Generate a new BLE HMAC key and show it once for the room's firmware.

    The previous key stops working at once: the board must be reflashed.
    """
    res = (supabase_admin.table("beacons").select("id, room_name, ble_room_code")
           .eq("id", beacon_id).maybe_single().execute())
    beacon = res.data if res else None
    if not beacon:
        flash("ไม่พบอุปกรณ์", "danger")
        return redirect(url_for("admin.beacons"))
    secret = secrets.token_hex(32)
    try:
        supabase_admin.table("beacons").update({"ble_secret": secret}) \
            .eq("id", beacon_id).execute()
    except Exception as e:
        flash(f"สร้าง secret ไม่สำเร็จ: {_friendly_error(e)}", "danger")
        return redirect(url_for("admin.beacons"))
    log_audit_event(supabase_admin, actor_id=session["user_id"], actor_role="admin",
                    event_type="beacon_secret_rotated", target_id=beacon_id)
    response = make_response(render_template(
        "admin/beacon_secret.html", beacon=beacon, secret=secret))
    response.headers["Cache-Control"] = "no-store"
    return response


def _line_hwid_field():
    """{"line_hwid": ...} from the form when LINE Beacon is on (10 hex chars from LINE OA Manager)."""
    from flask import current_app
    if not current_app.config.get("LINE_BEACON_ENABLED"):
        return {}
    value = (request.form.get("line_hwid") or "").strip().lower() or None
    if value is not None and not (len(value) == 10 and all(c in "0123456789abcdef" for c in value)):
        raise ValueError("LINE HWID ต้องเป็นเลขฐานสิบหก 10 ตัว")
    return {"line_hwid": value}


# Thai vowel and tone marks that sit above or below the letter before them. A room
# name starting with one was typed with the Thai keyboard still on (2026-12-01:
# "ุ6602" looked like 6602 but was another room).
_THAI_MARKS = set("\u0e31\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e3a"
                  "\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4d\u0e4e")


def clean_room_name(value):
    """The room name with spaces tidied; ValueError when empty, too long or mistyped."""
    room = " ".join((value or "").split())
    if not room:
        raise ValueError("กรุณากรอกชื่อห้อง")
    if len(room) > 40:
        raise ValueError("ชื่อห้องยาวเกิน 40 ตัว")
    if room[0] in _THAI_MARKS:
        raise ValueError("ชื่อห้องขึ้นต้นด้วยสระหรือวรรณยุกต์ (เช่น ุ) น่าจะพิมพ์ตอนแป้นยังเป็นภาษาไทย กรุณาพิมพ์ใหม่")
    return room


def _board_fields(beacon_id=None):
    """Room name and board code from the form (2026-12-01: the only fields the boards use).

    The board code is the firmware's ROOM_ID: 1-8 printable ASCII characters, and no
    other board may use it, so a phone hearing it knows which board's key to check.
    """
    room = clean_room_name(request.form.get("room_name"))
    code = (request.form.get("ble_room_code") or "").strip()
    if not (1 <= len(code) <= 8 and all(33 <= ord(c) <= 126 for c in code)):
        raise ValueError("รหัสบอร์ดต้องเป็นตัวอังกฤษ ตัวเลข หรือ - ไม่เกิน 8 ตัว และไม่มีช่องว่าง")
    taken = (supabase_admin.table("beacons").select("id").eq("ble_room_code", code).execute().data or [])
    if any(row.get("id") != beacon_id for row in taken):
        raise ValueError(f"รหัสบอร์ด {code} มีบอร์ดอื่นใช้อยู่แล้ว")
    return {"room_name": room, "ble_room_code": code}


@admin_bp.route("/beacons/add", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def beacon_add():
    import uuid
    try:
        supabase_admin.table("beacons").insert({
            # uuid/major/minor belong to the old iBeacon check: still NOT NULL, no longer read.
            "uuid": str(uuid.uuid4()).upper(), "major": 1, "minor": 1,
            **_board_fields(),
            "is_active": True,
            **_line_hwid_field(),
        }).execute()
        flash("เพิ่มบอร์ดแล้ว — กด \"สร้าง secret\" แล้วใส่รหัสลับในบอร์ดก่อนใช้งาน", "success")
    except ValueError as e:
        flash(f"เพิ่มไม่สำเร็จ: {e}", "danger")
    except Exception as e:
        flash(f"เพิ่มไม่สำเร็จ: {_friendly_error(e)}", "danger")
    return redirect(url_for("admin.beacons"))


@admin_bp.route("/beacons/<beacon_id>/edit", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def beacon_edit(beacon_id):
    try:
        supabase_admin.table("beacons").update({
            **_board_fields(beacon_id),
            "is_active": request.form.get("is_active") == "on",
            **_line_hwid_field(),
        }).eq("id", beacon_id).execute()
        flash("แก้ไขบอร์ดแล้ว", "success")
    except ValueError as e:
        flash(f"แก้ไขไม่สำเร็จ: {e}", "danger")
    except Exception as e:
        flash(f"แก้ไขไม่สำเร็จ: {_friendly_error(e)}", "danger")
    return redirect(url_for("admin.beacons"))


@admin_bp.route("/beacons/rooms/rename", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def room_rename():
    """Rename a room: every board with the old room name gets the new one (2026-12-01).

    Classes point at a board, not at the name, so they follow. A new name that
    another room already has moves these boards into that room.
    """
    old = request.form.get("old_name") or ""
    try:
        new = clean_room_name(request.form.get("new_name"))
        if new == old:
            return redirect(url_for("admin.beacons"))
        rows = (supabase_admin.table("beacons").select("id").eq("room_name", new).execute().data or [])
        moved = (supabase_admin.table("beacons").update({"room_name": new})
                 .eq("room_name", old).execute().data or [])
    except ValueError as e:
        flash(f"แก้ชื่อห้องไม่สำเร็จ: {e}", "danger")
        return redirect(url_for("admin.beacons"))
    except Exception as e:
        flash(f"แก้ชื่อห้องไม่สำเร็จ: {_friendly_error(e)}", "danger")
        return redirect(url_for("admin.beacons"))
    if not moved:
        flash("ไม่พบห้องนี้", "danger")
        return redirect(url_for("admin.beacons"))
    # audit_logs.event_type has a fixed list; this is not a security event.
    _log.info("[ADMIN] room renamed %r -> %r (%d boards) by=%s", old, new, len(moved), session["user_id"])
    if rows:
        flash(f"ย้ายบอร์ด {len(moved)} ตัวไปรวมกับห้อง {new} แล้ว", "success")
    else:
        flash(f"เปลี่ยนชื่อห้องเป็น {new} แล้ว", "success")
    return redirect(url_for("admin.beacons"))


RSSI_MIN_RANGE = (-100, -40)


def clean_rssi_min(value):
    """The room's signal cut-off in dBm from the form, None for blank (= off); ValueError otherwise."""
    text = (value or "").strip().replace("−", "-")
    if not text:
        return None
    try:
        cut = int(text)
    except ValueError:
        raise ValueError("เกณฑ์สัญญาณต้องเป็นเลขจำนวนเต็ม เช่น -66") from None
    low, high = RSSI_MIN_RANGE
    if not low <= cut <= high:
        raise ValueError(f"เกณฑ์สัญญาณต้องอยู่ระหว่าง {low} ถึง {high} dBm")
    return cut


@admin_bp.route("/beacons/rooms/rssi", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def room_rssi():
    """Set or clear a room's signal cut-off (Phase 27b, 2026-12-03).

    Check-in rejects a board check-in heard weaker than this (api_checkin._rssi_gate).
    Blank turns the check off for the room. rssi_board (Phase 29, 2026-12-04): only that
    board of the room is measured and the others get no cut; blank = every board.
    """
    room = request.form.get("room_name") or ""
    board = (request.form.get("rssi_board") or "").strip()
    try:
        cut = clean_rssi_min(request.form.get("rssi_min"))
        if board and cut is not None:
            codes = [b.get("ble_room_code") for b in (supabase_admin.table("beacons")
                     .select("ble_room_code").eq("room_name", room).execute().data or [])]
            if board not in codes:
                raise ValueError(f"ห้อง {room} ไม่มีบอร์ด {board}")
            updated = (supabase_admin.table("beacons").update({"rssi_min": cut})
                       .eq("room_name", room).eq("ble_room_code", board).execute().data or [])
            (supabase_admin.table("beacons").update({"rssi_min": None})
             .eq("room_name", room).neq("ble_room_code", board).execute())
        else:
            board = ""
            updated = (supabase_admin.table("beacons").update({"rssi_min": cut})
                       .eq("room_name", room).execute().data or [])
    except ValueError as e:
        flash(f"ตั้งเกณฑ์สัญญาณไม่สำเร็จ: {e}", "danger")
        return redirect(url_for("admin.beacons"))
    except Exception as e:
        flash(f"ตั้งเกณฑ์สัญญาณไม่สำเร็จ: {_friendly_error(e)}", "danger")
        return redirect(url_for("admin.beacons"))
    if not updated:
        flash("ไม่พบห้องนี้", "danger")
        return redirect(url_for("admin.beacons"))
    _log.info("[ADMIN] room %r rssi_min=%s board=%s (%d boards) by=%s", room, cut, board or "all",
              len(updated), session["user_id"])
    if cut is None:
        flash(f"ปิดการตรวจสัญญาณของห้อง {room} แล้ว", "success")
    elif board:
        flash(f"ห้อง {room}: วัดจากบอร์ด {board} อย่างเดียว เช็คชื่อได้เมื่อสัญญาณแรงกว่า {cut} dBm", "success")
    else:
        flash(f"ห้อง {room}: เช็คชื่อได้เมื่อสัญญาณแรงกว่า {cut} dBm", "success")
    return redirect(url_for("admin.beacons"))


@admin_bp.route("/beacons/<beacon_id>/delete", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def beacon_delete(beacon_id):
    try:
        supabase_admin.table("beacons").delete().eq("id", beacon_id).execute()
        flash("ลบ Beacon แล้ว", "success")
    except Exception as e:
        flash(f"ลบไม่สำเร็จ: {_friendly_error(e)}", "danger")
    return redirect(url_for("admin.beacons"))


# ─── Session Management ───────────────────────────────────────

@admin_bp.route("/sessions")
@login_required
@role_required("admin")
def sessions():
    """Old menu page: a course's sessions (make-up classes too) now live on its page."""
    return redirect(url_for("admin.courses"))


def split_course_sessions(rows, schedules=(), now=None):
    """(coming, past) for the course page. coming = open now or not started yet,
    soonest first; past = the rest, newest first. Each row gains "end" (closed at, or
    its planned end) and "off_schedule": its weekday and start time match none of the
    course's schedules (a make-up class, or one whose schedule was deleted since)."""
    from datetime import datetime, timezone, timedelta
    now = now or datetime.now(timezone.utc)
    thai = timezone(timedelta(hours=7))
    slots = {(s.get("day_of_week"), str(s.get("start_time") or "")[:5]) for s in schedules}

    def moment(value):
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None

    coming, past = [], []
    for row in rows:
        row["end"] = row.get("end_time") or row.get("planned_end")
        start = moment(row.get("start_time"))
        local = start.astimezone(thai) if start else None
        row["off_schedule"] = not local or (local.weekday(), local.strftime("%H:%M")) not in slots
        upcoming = start is not None and start > now and not row.get("end_time")
        (coming if row.get("is_open") or upcoming else past).append(row)
    coming.sort(key=lambda r: r.get("start_time") or "")
    past.sort(key=lambda r: r.get("start_time") or "", reverse=True)
    return coming, past


@admin_bp.route("/sessions/create", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def session_create():
    """One-off session on a chosen date and time. Created closed: the teacher opens it;
    the scheduler closes it at planned_end (it has no weekly schedule)."""
    from datetime import datetime, timezone, timedelta
    course_id = request.form.get("course_id")
    beacon_id = request.form.get("beacon_id")
    day       = request.form.get("date", "").strip()
    start_s   = request.form.get("start_time", "").strip()
    end_s     = request.form.get("end_time", "").strip()
    back = url_for("admin.course_detail", course_id=course_id) if course_id else url_for("admin.courses")

    if not all([course_id, beacon_id, day, start_s, end_s]):
        flash("กรุณากรอกข้อมูลให้ครบ", "danger")
        return redirect(back)
    thai = timezone(timedelta(hours=7))
    try:
        start = datetime.strptime(f"{day} {start_s}", "%Y-%m-%d %H:%M").replace(tzinfo=thai)
        end   = datetime.strptime(f"{day} {end_s}", "%Y-%m-%d %H:%M").replace(tzinfo=thai)
    except ValueError:
        flash("วันที่หรือเวลาไม่ถูกต้อง", "danger")
        return redirect(back)
    if end <= start:
        flash("เวลาจบต้องอยู่หลังเวลาเริ่ม", "danger")
        return redirect(back)
    if end <= datetime.now(timezone.utc):
        flash("ช่วงเวลานี้ผ่านไปแล้ว", "danger")
        return redirect(back)

    course = (supabase_admin.table("courses").select("code, name")
              .eq("id", course_id).maybe_single().execute())
    course = (course.data if course else None) or {}
    title = f"{course.get('code', '')} {day} ({start_s}–{end_s})"

    try:
        supabase_admin.table("sessions").insert({
            "course_id":   course_id,
            "beacon_id":   beacon_id,
            "title":       title,
            "start_time":  start.astimezone(timezone.utc).isoformat(),
            "planned_end": end.astimezone(timezone.utc).isoformat(),
            "is_open":     False,
        }).execute()
        flash(f"สร้างคาบชดเชย '{title}' แล้ว — อาจารย์กดเปิดได้ตั้งแต่ใกล้เวลาเริ่ม ระบบปิดให้เองตอน {end_s}", "success")
    except Exception as e:
        flash(f"สร้างไม่สำเร็จ: {_friendly_error(e)}", "danger")
    return redirect(back)


@admin_bp.route("/sessions/<session_id>/delete", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def session_delete(session_id):
    course_id = request.form.get("course_id")
    try:
        supabase_admin.table("sessions").delete().eq("id", session_id).execute()
        flash("ลบคาบเรียนแล้ว", "success")
    except Exception as e:
        flash(f"ลบไม่สำเร็จ: {_friendly_error(e)}", "danger")
    return redirect(url_for("admin.course_detail", course_id=course_id) if course_id else url_for("admin.courses"))


# ─── Biometrics Status ────────────────────────────────────────

# ─── Course Management ────────────────────────────────────────

@admin_bp.route("/courses")
@login_required
@role_required("admin")
def courses():
    """Courses in faculty tabs, grouped under each major. A course has one main major
    (courses.major_id) and may be shared with other majors, also in other faculties
    (course_majors); a shared course shows under every one of its majors."""
    from app.services import academic
    catalog_read = _reads.submit(academic.catalog)
    courses_read = _reads.submit(lambda: (
        supabase_admin.table("courses")
        .select("*, users(full_name), course_enrollments(count), course_majors(major_id)")
        .eq("is_active", True)
        .order("code")
        .execute()
        .data or []
    ))
    # Teachers for the add-course picker, filtered by faculty and major in the
    # browser. A retired teacher gets no new course. A teacher without a major
    # belongs to their stored faculty.
    teachers = (
        supabase_admin.table("users")
        .select("id, full_name, teacher_code, major_id, faculty_id")
        .eq("role", "teacher")
        .eq("is_active", True)
        .order("full_name")
        .execute()
        .data or []
    )
    courses_data = courses_read.result()
    faculties, majors_by_id = catalog_read.result()

    # Term filter (2026-12-02): the current term first; "none" = courses not yet
    # in a term, "all" = every course. A term view shows what runs in that term.
    terms = _term_rows()
    current = academic.pick_current(terms)
    term_names = {t["id"]: t["name"] for t in terms}
    term_sel = request.args.get("term") or (current["id"] if current else "all")
    if term_sel not in term_names and term_sel not in ("all", "none"):
        term_sel = current["id"] if current else "all"
    if term_sel == "none":
        courses_data = [c for c in courses_data if not c.get("term_id")]
    elif term_sel != "all":
        chosen = next(t for t in terms if t["id"] == term_sel)
        courses_data = [c for c in courses_data if academic.in_term(c, chosen)]
    # The add form offers the current term and the ones set ahead.
    add_terms = [t for t in terms
                 if not current or str(t["start_date"]) >= str(current["start_date"])]
    add_terms.reverse()                     # oldest (the current one) first

    # จัดกลุ่มโดย (code, name, teacher_id, major, term): one card per course, its rows are the secs
    groups = {}
    for c in courses_data:
        # course_enrollments(count) comes back as [{"count": n}]
        c["enrollment_count"] = ((c.pop("course_enrollments", None) or [{}])[0]).get("count", 0)
        shared = {r["major_id"] for r in (c.pop("course_majors", None) or [])}
        key = (c["code"], c["name"], c["teacher_id"], c.get("major_id"), c.get("term_id"))
        if key not in groups:
            groups[key] = {"code": c["code"], "name": c["name"], "major_id": c.get("major_id"),
                           "teacher": c.get("users") or {}, "semester": c["semester"],
                           "term_name": term_names.get(c.get("term_id")),
                           "sections": [], "shared_ids": set()}
        groups[key]["sections"].append(c)
        groups[key]["shared_ids"] |= shared
    for g in groups.values():
        # Numeric secs in order; a blank sec (None) sorts first instead of crashing the page.
        g["sections"].sort(key=lambda s: (str(s.get("section") or "").zfill(4)))
        g["shared_ids"] = sorted((m for m in g["shared_ids"]
                                  if m in majors_by_id and m != g["major_id"]),
                                 key=lambda m: _major_label(majors_by_id[m]))
        # Every major of the course, main first, for the chips on the card.
        mains = [g["major_id"]] if g["major_id"] in majors_by_id else []
        g["major_labels"] = [{"label": _major_label(majors_by_id[m]), "main": m == g["major_id"]}
                             for m in mains + g["shared_ids"]]

    by_major = {}
    unassigned = []
    for g in groups.values():
        if g["major_id"] in majors_by_id:
            by_major.setdefault(g["major_id"], []).append(g)
        else:
            unassigned.append(g)
        for m in g["shared_ids"]:
            by_major.setdefault(m, []).append(g)
    for f in faculties:
        seen = set()   # a course shared by two majors of one faculty counts once
        for m in f["majors"]:
            m["course_groups"] = sorted(by_major.get(m["id"], []), key=lambda g: g["code"])
            seen.update(id(g) for g in m["course_groups"])
        f["course_count"] = len(seen)
    for t in teachers:
        major = majors_by_id.get(t.get("major_id"))
        faculty = (major or {}).get("faculty") or academic.teacher_faculty(t, faculties) or {}
        t["faculty_id"] = faculty.get("id") or ""
        t["where"] = " · ".join(x for x in (faculty.get("code"), (major or {}).get("code")) if x)

    return render_template("admin/courses.html", faculties=faculties, unassigned=unassigned,
                           total=len(groups), teachers=teachers, terms=terms,
                           term_sel=term_sel, current_term=current, add_terms=add_terms)


def _term_rows():
    """Terms, newest first; [] before the terms migration."""
    try:
        return (supabase_admin.table("terms").select("id, name, start_date, weeks")
                .order("start_date", desc=True).limit(24).execute().data or [])
    except Exception:
        return []


def _same_course(query, course):
    """Narrow a courses query to the secs of this course: same code, teacher and
    term (or semester for a course that is not in a term)."""
    query = query.eq("code", course["code"]).eq("teacher_id", course["teacher_id"])
    if course.get("term_id"):
        return query.eq("term_id", course["term_id"])
    return query.eq("semester", course["semester"]).is_("term_id", "null")


def _major_label(m):
    """'CoC · SE' for a major dict from academic.catalog()."""
    return f"{m['faculty']['code']} · {m['code']}" if m.get("faculty") else m["code"]


def _shared_major_ids(form, majors_by_id, main_id):
    """Checked shared majors from a form: known ids only, never the main major."""
    return sorted({m for m in form.getlist("shared_major_ids") if m in majors_by_id and m != main_id})


def _set_shared_majors(course_ids, major_ids):
    """Replace the shared majors of these course rows (all secs of one course)."""
    if not course_ids:
        return
    supabase_admin.table("course_majors").delete().in_("course_id", course_ids).execute()
    rows = [{"course_id": c, "major_id": m} for c in course_ids for m in major_ids]
    if rows:
        supabase_admin.table("course_majors").insert(rows).execute()


@admin_bp.route("/courses/<course_id>/major", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def course_major_update(course_id):
    """Set a course's main major and its shared majors (all its secs)."""
    from app.services import academic
    _, majors_by_id = academic.catalog()
    major_id = request.form.get("major_id", "")
    if major_id not in majors_by_id:
        flash("กรุณาเลือกสาขาหลัก", "danger")
        return redirect(url_for("admin.courses"))
    shared = _shared_major_ids(request.form, majors_by_id, major_id)
    res = (supabase_admin.table("courses").select("code, teacher_id, semester, term_id")
           .eq("id", course_id).maybe_single().execute())
    course = res.data if res else None
    if not course:
        flash("ไม่พบวิชา", "danger")
        return redirect(url_for("admin.courses"))
    try:
        secs = (_same_course(supabase_admin.table("courses").update({"major_id": major_id}),
                             course).execute().data or [])
        _set_shared_majors([s["id"] for s in secs], shared)
        msg = f"บันทึกสาขาวิชา {course['code']} แล้ว: หลัก {_major_label(majors_by_id[major_id])}"
        if shared:
            msg += " · ร่วมกับ " + ", ".join(_major_label(majors_by_id[m]) for m in shared)
        flash(msg, "success")
    except Exception as e:
        flash(f"บันทึกไม่สำเร็จ: {_friendly_error(e)}", "danger")
    return redirect(url_for("admin.courses") + f"#tab-{majors_by_id[major_id]['faculty_id']}.{major_id}")


@admin_bp.route("/courses/add", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def course_add():
    code       = request.form.get("code", "").strip()
    name       = request.form.get("name", "").strip()
    teacher_id = request.form.get("teacher_id", "").strip()
    semester   = request.form.get("semester", "").strip()
    term_id    = request.form.get("term_id", "").strip()
    # A blank sec became NULL and broke the courses page (2026-11-30); default to sec 1.
    section    = request.form.get("section", "").strip() or "1"
    major_id   = request.form.get("major_id", "").strip()

    from app.services import academic
    # A course belongs to a term (2026-12-02); its semester comes from the term
    # name. Without any term set, the semester is chosen in the form.
    terms = _term_rows()
    if terms:
        term = next((t for t in terms if t["id"] == term_id), None)
        if not term:
            flash("กรุณาเลือกเทอม", "danger")
            return redirect(url_for("admin.courses"))
        semester = academic.term_semester(term["name"]) or semester
    else:
        term_id = None

    if not all([code, name, teacher_id, semester, major_id]):
        flash("กรุณากรอกข้อมูลให้ครบ (รวมสาขา)", "danger")
        return redirect(url_for("admin.courses"))

    _, majors_by_id = academic.catalog()
    if major_id not in majors_by_id:
        flash("ไม่พบสาขานี้", "danger")
        return redirect(url_for("admin.courses"))

    shared = _shared_major_ids(request.form, majors_by_id, major_id)
    try:
        rows = supabase_admin.table("courses").insert({
            "code":       code,
            "name":       name,
            "teacher_id": teacher_id,
            "semester":   int(semester),
            "section":    section,
            "major_id":   major_id,
            "term_id":    term_id,
            "is_active":  True,
        }).execute().data or []
        _set_shared_majors([r["id"] for r in rows], shared)
        flash(f"เพิ่มวิชา {code} สำเร็จ", "success")
    except Exception as e:
        flash(f"เพิ่มวิชาไม่สำเร็จ: {_friendly_error(e)}", "danger")

    back = {"term": term_id} if term_id else {}
    return redirect(url_for("admin.courses", **back) + f"#tab-{majors_by_id[major_id]['faculty_id']}.{major_id}")


@admin_bp.route("/courses/<course_id>/add-section", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def section_add(course_id):
    # ดึง course ต้นแบบ
    parent = (
        supabase_admin.table("courses")
        .select("code, name, teacher_id, semester, term_id, major_id, course_majors(major_id)")
        .eq("id", course_id)
        .maybe_single()
        .execute()
    )
    parent = parent.data if parent else None
    if not parent:
        flash("ไม่พบวิชา", "danger")
        return redirect(url_for("admin.courses"))

    # หา section สูงสุดของวิชานี้
    siblings = (_same_course(supabase_admin.table("courses").select("section"), parent)
                .execute().data or [])
    max_sec = 1
    for s in siblings:
        try:
            v = int(s["section"] or 0)
            if v > max_sec:
                max_sec = v
        except (ValueError, TypeError):
            pass
    next_sec = str(max_sec + 1)

    try:
        rows = supabase_admin.table("courses").insert({
            "code":       parent["code"],
            "name":       parent["name"],
            "teacher_id": parent["teacher_id"],
            "semester":   parent["semester"],
            "section":    next_sec,
            "major_id":   parent.get("major_id"),
            "term_id":    parent.get("term_id"),
            "is_active":  True,
        }).execute().data or []
        # The new sec is shared with the same majors as the sec it was copied from.
        _set_shared_majors([r["id"] for r in rows],
                           [r["major_id"] for r in (parent.get("course_majors") or [])])
        flash(f"เพิ่ม sec {next_sec} สำเร็จ", "success")
    except Exception as e:
        rows = []
        flash(f"เพิ่มไม่สำเร็จ: {_friendly_error(e)}", "danger")

    # Back to the same faculty/major tab, scrolled to this course with the new sec marked
    # (2026-12-09; it used to land on the first tab of the courses page).
    back = {"term": parent["term_id"]} if parent.get("term_id") else {"term": "none"}
    back["at"] = rows[0]["id"] if rows else course_id
    tab = "#tab-none"
    if parent.get("major_id"):
        try:
            major = (supabase_admin.table("majors").select("faculty_id")
                     .eq("id", parent["major_id"]).maybe_single().execute())
            if major and major.data:
                tab = f"#tab-{major.data['faculty_id']}.{parent['major_id']}"
        except Exception:
            tab = ""   # the page then opens its default tab, as before
    return redirect(url_for("admin.courses", **back) + tab)


@admin_bp.route("/courses/<course_id>")
@login_required
@role_required("admin")
def course_detail(course_id):
    # The four lists start with the course read instead of after it.
    # นักศึกษาที่ enroll แล้ว
    enrolled_read = _reads.submit(lambda: (
        supabase_admin.table("course_enrollments")
        .select("id, student_id, users(full_name, student_id, major_id, year_level)")
        .eq("course_id", course_id)
        .execute()
        .data or []
    ))
    from app.services import academic
    flt = academic.parse_filter(request.args)
    catalog_read = _reads.submit(academic.catalog)
    # นักศึกษาทั้งหมด (ที่ยังไม่ได้ enroll คัดด้านล่าง)
    students_read = _reads.submit(lambda: (
        supabase_admin.table("users")
        .select("id, full_name, student_id, major_id, year_level")
        .eq("role", "student")
        .order("full_name")
        .execute()
        .data or []
    ))
    schedules_read = _reads.submit(lambda: (
        supabase_admin.table("schedules")
        .select("*, beacons(room_name)")
        .eq("course_id", course_id)
        .order("day_of_week")
        .execute()
        .data or []
    ))
    beacons_read = _reads.submit(lambda: (
        supabase_admin.table("beacons")
        .select("id, room_name, ble_room_code")
        .eq("is_active", True)
        .order("room_name")
        .execute()
        .data or []
    ))
    sessions_read = _reads.submit(lambda: (
        supabase_admin.table("sessions")
        .select("id, start_time, end_time, planned_end, is_open, beacons(room_name)")
        .eq("course_id", course_id)
        .execute()
        .data or []
    ))
    course = (
        supabase_admin.table("courses")
        .select("*, users(full_name)")
        .eq("id", course_id)
        .maybe_single()
        .execute()
    )
    course = course.data if course else None
    if not course:
        for read in (enrolled_read, students_read, schedules_read, beacons_read, catalog_read, sessions_read):
            read.cancel()
        flash("ไม่พบวิชานี้", "danger")
        return redirect(url_for("admin.courses"))

    enrolled = enrolled_read.result()
    enrolled_ids = {e["student_id"] for e in enrolled}
    available = [s for s in students_read.result() if s["id"] not in enrolled_ids]
    schedules = schedules_read.result()
    beacons = one_board_per_room(beacons_read.result())
    faculties, majors_by_id = catalog_read.result()
    enrolled_total = len(enrolled)
    academic.apply_years(enrolled, key="users")
    academic.apply_years(available)
    if academic.is_active(flt):
        enrolled = [e for e in enrolled if academic.matches(e.get("users"), flt, majors_by_id)]
    for e in enrolled:
        e["academic"] = academic.label(e.get("users"), majors_by_id)
    for s in available:
        s["academic"] = academic.label(s, majors_by_id)
        major = majors_by_id.get(s.get("major_id"))
        s["faculty_id"] = major["faculty_id"] if major else ""   # for the add-students dropdowns

    sessions_all = sessions_read.result()
    for s in schedules:   # the delete button says how many classes go with it
        s["class_count"] = len(schedule_sessions(sessions_all, s))
    sessions_coming, sessions_past = split_course_sessions(sessions_all, schedules)
    return render_template("admin/course_detail.html",
                           course=course, enrolled=enrolled, enrolled_total=enrolled_total,
                           available=available, schedules=schedules,
                           beacons=beacons, faculties=faculties, flt=flt,
                           sessions_coming=sessions_coming, sessions_past=sessions_past)


@admin_bp.route("/courses/<course_id>/enroll", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def course_enroll(course_id):
    student_ids = request.form.getlist("student_ids")
    if not student_ids:
        flash("กรุณาเลือกนักศึกษาอย่างน้อย 1 คน", "danger")
        return redirect(url_for("admin.course_detail", course_id=course_id))

    rows = [{"course_id": course_id, "student_id": sid} for sid in student_ids]
    try:
        supabase_admin.table("course_enrollments").insert(rows).execute()
        flash(f"เพิ่มนักศึกษา {len(rows)} คน สำเร็จ", "success")
    except Exception as e:
        flash(f"เพิ่มไม่สำเร็จ: {_friendly_error(e)}", "danger")

    return redirect(url_for("admin.course_detail", course_id=course_id))


@admin_bp.route("/courses/<course_id>/unenroll/<student_id>", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def course_unenroll(course_id, student_id):
    try:
        supabase_admin.table("course_enrollments") \
            .delete() \
            .eq("course_id", course_id) \
            .eq("student_id", student_id) \
            .execute()
        flash("ลบนักศึกษาออกจากวิชาสำเร็จ", "success")
    except Exception as e:
        flash(f"ลบไม่สำเร็จ: {_friendly_error(e)}", "danger")

    return redirect(url_for("admin.course_detail", course_id=course_id))


# ─── Schedule Management ──────────────────────────────────────

@admin_bp.route("/courses/<course_id>/import-csv", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def course_import_csv(course_id):
    file = request.files.get("csv_file")
    if not file or not file.filename.endswith(".csv"):
        flash("กรุณาอัพโหลดไฟล์ .csv", "danger")
        return redirect(url_for("admin.course_detail", course_id=course_id))

    stream = io.StringIO(file.stream.read().decode("utf-8-sig"))
    rows = list(csv.DictReader(stream))
    if rows and "student_id" not in rows[0]:
        flash("ไฟล์ต้องมีคอลัมน์ student_id", "danger")
        return redirect(url_for("admin.course_detail", course_id=course_id))

    # Students are matched by student ID only (2026-12-02). Accounts are made on the
    # user import page, which shows the temporary passwords; this one only enrols.
    wanted = {(r.get("student_id") or "").strip() for r in rows} - {""}
    students = {}
    if wanted:
        students = {u["student_id"]: u["id"] for u in (
            supabase_admin.table("users").select("id, student_id").eq("role", "student")
            .in_("student_id", sorted(wanted)).execute().data or [])}
    enrolled = {e["student_id"] for e in (
        supabase_admin.table("course_enrollments").select("student_id")
        .eq("course_id", course_id).execute().data or [])}

    enrolled_count = 0
    already = 0
    error_rows = []
    for i, row in enumerate(rows, start=2):
        sid = (row.get("student_id") or "").strip()
        if not sid:
            error_rows.append(f"แถว {i}: student_id ว่าง")
            continue
        uid = students.get(sid)
        if not uid:
            error_rows.append(f"แถว {i}: ไม่พบนักศึกษารหัส {sid} (เพิ่มที่หน้านำเข้าผู้ใช้ก่อน)")
            continue
        if uid in enrolled:
            already += 1
            continue
        try:
            supabase_admin.table("course_enrollments").insert({
                "course_id": course_id, "student_id": uid,
            }).execute()
            enrolled.add(uid)
            enrolled_count += 1
        except Exception as e:
            error_rows.append(f"แถว {i} ({sid}) เพิ่มเข้ารายวิชาไม่สำเร็จ: {_friendly_error(e)}")

    if enrolled_count:
        flash(f"เพิ่มนักศึกษาเข้ารายวิชา {enrolled_count} คน", "success")
    if already:
        flash(f"อยู่ในรายวิชาแล้ว {already} คน", "info")
    for err in error_rows:
        flash(err, "danger")

    return redirect(url_for("admin.course_detail", course_id=course_id))


@admin_bp.route("/courses/<course_id>/schedules/add", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def schedule_add(course_id):
    day_of_week = request.form.get("day_of_week")
    start_time  = request.form.get("start_time")
    end_time    = request.form.get("end_time")
    beacon_id   = request.form.get("beacon_id") or None

    if not all([day_of_week, start_time, end_time]):
        flash("กรุณากรอกข้อมูลให้ครบ", "danger")
        return redirect(url_for("admin.course_detail", course_id=course_id))
    if end_time[:5] <= start_time[:5]:
        # A class cannot end before it starts (2026-12-01: 20:34-13:34 was saved and its
        # class could never be created). "HH:MM" strings compare in time order.
        flash(f"เวลาจบ ({end_time[:5]}) ต้องหลังเวลาเริ่ม ({start_time[:5]})", "danger")
        return redirect(url_for("admin.course_detail", course_id=course_id))

    try:
        supabase_admin.table("schedules").insert({
            "course_id":   course_id,
            "day_of_week": int(day_of_week),
            "start_time":  start_time,
            "end_time":    end_time,
            "beacon_id":   beacon_id,
        }).execute()
    except Exception as e:
        flash(f"เพิ่มไม่สำเร็จ: {_friendly_error(e)}", "danger")
        return redirect(url_for("admin.course_detail", course_id=course_id))

    message = "เพิ่มตารางเรียนสำเร็จ"
    from datetime import datetime
    from app import scheduler
    if int(day_of_week) == datetime.now(scheduler.TZ_THAI).weekday():
        # Today's class: create it now instead of on the scheduler's next minute
        # (2026-12-01: the admin saw nothing on the teacher's page for up to a minute).
        if scheduler.auto_manage_sessions():
            message += " — สร้างคาบของวันนี้แล้ว"
    flash(message, "success")
    return redirect(url_for("admin.course_detail", course_id=course_id))


@admin_bp.route("/courses/<course_id>/schedules/<schedule_id>/delete", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def schedule_delete(course_id, schedule_id):
    """Delete a weekly time and every class made from it, past ones too (owner decision
    2026-12-01): their check-ins go with them. A class whose time another schedule of the
    course still has is kept."""
    try:
        sch = (supabase_admin.table("schedules").select("id, course_id, day_of_week, start_time")
               .eq("id", schedule_id).eq("course_id", course_id).maybe_single().execute())
        sch = sch.data if sch else None
        if not sch:
            flash("ไม่พบตารางเรียนนี้", "danger")
            return redirect(url_for("admin.course_detail", course_id=course_id))
        others = (supabase_admin.table("schedules").select("day_of_week, start_time")
                  .eq("course_id", course_id).neq("id", schedule_id).execute().data or [])
        rows = (supabase_admin.table("sessions").select("id, start_time")
                .eq("course_id", course_id).execute().data or [])
        doomed = [] if _slot(sch) in {_slot(o) for o in others} else schedule_sessions(rows, sch)
        # The schedule first: the scheduler cannot make today's class again meanwhile.
        supabase_admin.table("schedules").delete().eq("id", schedule_id).execute()
        if doomed:
            supabase_admin.table("sessions").delete().in_("id", [r["id"] for r in doomed]).execute()
        flash(f"ลบตารางเรียนและคาบของเวลานี้ {len(doomed)} คาบแล้ว" if doomed else "ลบตารางเรียนแล้ว", "success")
    except Exception as e:
        flash(f"ลบไม่สำเร็จ: {_friendly_error(e)}", "danger")

    return redirect(url_for("admin.course_detail", course_id=course_id))


def _slot(sch):
    return sch.get("day_of_week"), str(sch.get("start_time") or "")[:5]


def schedule_sessions(rows, sch):
    """The classes of a course made from this weekly time: same weekday and start (Bangkok)."""
    from datetime import datetime, timezone, timedelta
    thai = timezone(timedelta(hours=7))
    found = []
    for row in rows:
        try:
            local = datetime.fromisoformat(str(row.get("start_time")).replace("Z", "+00:00")).astimezone(thai)
        except (TypeError, ValueError):
            continue
        if (local.weekday(), local.strftime("%H:%M")) == _slot(sch):
            found.append(row)
    return found


# ─── Term (whole-term Excel export) ───────────────────────────

@admin_bp.route("/term", methods=["GET", "POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def term():
    """Terms. The current one is the latest that has started; one set ahead
    starts by itself on its start date (2026-12-02)."""
    from app.services import academic
    if request.method == "POST":
        from datetime import date
        name = request.form.get("name", "").strip()
        try:
            start = date.fromisoformat(request.form.get("start_date", ""))
            weeks = int(request.form.get("weeks", "16"))
        except ValueError:
            start, weeks = None, 0
        # "1/2569": the semester and year come from the name.
        if not _TERM_NAME.fullmatch(name) or start is None or not 1 <= weeks <= 30:
            flash("กรุณากรอกชื่อภาคเรียนแบบ 1/2569 วันเปิดเทอม และจำนวนสัปดาห์ (1–30)", "danger")
            return redirect(url_for("admin.term"))
        try:
            rows = supabase_admin.table("terms").insert({
                "name": name, "start_date": start.isoformat(), "weeks": weeks,
            }).execute().data or []
        except Exception as e:
            msg = ("มีภาคเรียนชื่อนี้แล้ว" if "terms_name_key" in str(e) else _friendly_error(e))
            flash(f"บันทึกไม่สำเร็จ: {msg}", "danger")
            return redirect(url_for("admin.term"))
        msg, note = f"ตั้งภาคเรียน {name} สำเร็จ", ""
        if rows:
            try:
                attached, copied, skipped, source = _fill_term(
                    rows[0], copy=request.form.get("copy_courses") == "1")
            except Exception as e:
                log_audit_event(supabase_admin, actor_id=session["user_id"], actor_role="admin",
                                event_type="term_set",
                                new_value=f"{name} {start.isoformat()} {weeks}w; course copy failed")
                flash(f"ตั้งภาคเรียน {name} แล้ว แต่คัดลอกวิชาไม่สำเร็จ: {_friendly_error(e)}", "warning")
                return redirect(url_for("admin.term"))
            if attached:
                msg += f" · ผูกวิชาที่รอเทอมนี้ {attached} วิชา"
            if copied:
                msg += f" · คัดลอก {copied} วิชาพร้อมตารางเรียนจาก {source} (ยังไม่มีนักศึกษา)"
            if skipped:
                msg += f" · ข้าม {skipped} วิชาที่อาจารย์ปิดบัญชีแล้ว"
            note = f"; attached {attached}, copied {copied} from {source}, skipped {skipped}"
        log_audit_event(supabase_admin, actor_id=session["user_id"], actor_role="admin",
                        event_type="term_set", new_value=f"{name} {start.isoformat()} {weeks}w{note}")
        flash(msg, "success")
        return redirect(url_for("admin.term"))

    try:
        terms = (supabase_admin.table("terms").select("id, name, start_date, weeks, created_at")
                 .order("start_date", desc=True).limit(8).execute().data or [])
    except Exception:
        terms = None  # migration 20260929_terms.sql not applied yet
    current = academic.pick_current(terms or [])
    # Last day with classes: start_date + weeks, minus one day (2026-12-02).
    from datetime import timedelta
    for t in terms or []:
        t["last_day"] = (academic.term_span(t)[1] - timedelta(days=1)).isoformat()
    # Courses per term, for the whole-term Excel buttons (one read).
    if terms:
        counts = {}
        for c in (supabase_admin.table("courses").select("term_id").eq("is_active", True)
                  .in_("term_id", [t["id"] for t in terms]).execute().data or []):
            counts[c["term_id"]] = counts.get(c["term_id"], 0) + 1
        for t in terms:
            t["course_count"] = counts.get(t["id"], 0)
    try:
        graduates = _graduates()
    except Exception:
        graduates = []
    return render_template("admin/term.html", terms=terms, current=current,
                           graduates=graduates, year_be=academic.academic_year())


@admin_bp.route("/term/<term_id>/export")
@login_required
@role_required("admin")
def term_export(term_id):
    """One Excel file for a whole term: a summary sheet and a sheet per course
    (2026-12-02). Only courses linked to the term; no students are changed."""
    import re as _re
    from datetime import datetime
    from flask import Response
    from app.services import attendance_export
    rows = (supabase_admin.table("terms").select("id, name, start_date, weeks")
            .eq("id", term_id).execute().data or [])
    if not rows:
        flash("ไม่พบภาคเรียนนี้", "danger")
        return redirect(url_for("admin.term"))
    term = rows[0]
    courses = (supabase_admin.table("courses")
               .select("id, code, name, section, users(full_name)")
               .eq("term_id", term_id).eq("is_active", True).order("code")
               .execute().data or [])
    courses.sort(key=lambda c: (c.get("code") or "", str(c.get("section") or "").zfill(4)))
    if not courses:
        flash(f"ภาคเรียน {term['name']} ยังไม่มีวิชา", "warning")
        return redirect(url_for("admin.term"))
    today = datetime.now(attendance_export.TZ).date()
    items = []
    for c in courses:
        dates, students = attendance_export.collect(supabase_admin, c["id"], term, today)
        items.append((c, (c.get("users") or {}).get("full_name"), dates, students))
    content = attendance_export.build_term_workbook(term, items)
    _log.info("[ADMIN] whole-term export %s (%d courses) by=%s", term["name"], len(items), session["user_id"])
    name = _re.sub(r"[^0-9A-Za-z_-]+", "-", term["name"]).strip("-")
    return Response(content,
                    mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f"attachment; filename=attendance_term_{name}.xlsx",
                             "Cache-Control": "no-store"})


GRADUATE_AFTER = 4      # a four-year degree: past year 4 a student has finished (2026-12-02)


def _graduates():
    """Active students whose year level from the ID is past year 4, e.g. ID 66...
    once term 1/2570 has started. The admin confirms who has really finished."""
    from app.services import academic
    rows = (supabase_admin.table("users")
            .select("id, full_name, student_id, major_id, year_level")
            .eq("role", "student").eq("is_active", True).order("student_id")
            .execute().data or [])
    academic.apply_years(rows)
    return [r for r in rows if r.get("year_from_id") and (r.get("year_level") or 0) > GRADUATE_AFTER]


@admin_bp.route("/term/graduate", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect_form
def term_graduate():
    """Close the accounts of the ticked students who have finished year 4. They
    show as graduated and the admin can restore one on the users page."""
    ticked = set(request.form.getlist("student_ids"))
    try:
        ids = [g["id"] for g in _graduates() if g["id"] in ticked]
        if not ids:
            flash("ยังไม่ได้เลือกนักศึกษา", "warning")
            return redirect(url_for("admin.term"))
        supabase_admin.table("users").update({"is_active": False}).in_("id", ids).execute()
    except Exception as e:
        flash(f"บันทึกไม่สำเร็จ: {_friendly_error(e)}", "danger")
        return redirect(url_for("admin.term"))
    for user_id in ids:
        log_audit_event(supabase_admin, actor_id=session["user_id"], actor_role="admin",
                        event_type="user_retired", target_id=user_id, new_value="graduated")
    flash(f"บันทึกจบการศึกษา {len(ids)} คนแล้ว เข้าระบบไม่ได้ แต่ประวัติยังอยู่ครบ "
          "คืนสถานะได้ที่หน้าผู้ใช้", "success")
    return redirect(url_for("admin.term"))


_TERM_NAME = re.compile(r"[123]/\d{4}")


def _fill_term(term, copy=True):
    """Give a new term its courses (2026-12-02).

    1. Courses waiting without a term whose semester matches join it
       (977-909, semester 2, joins 2/2569).
    2. With copy, the courses of the same semester last year (2/2568 for
       2/2569) are copied with their majors and weekly schedules, never their
       students. A course of a closed teacher account is skipped.

    Returns (attached, copied, skipped, source term name).
    """
    semester, year = term["name"].split("/")
    attached = (supabase_admin.table("courses").update({"term_id": term["id"]})
                .is_("term_id", "null").eq("semester", int(semester)).eq("is_active", True)
                .execute().data or [])
    source = f"{semester}/{int(year) - 1}"
    if not copy:
        return len(attached), 0, 0, source
    prev = (supabase_admin.table("terms").select("id").eq("name", source)
            .execute().data or [])
    if not prev:
        return len(attached), 0, 0, source
    old = (supabase_admin.table("courses")
           .select("id, code, name, teacher_id, semester, section, major_id, "
                   "users(is_active), course_majors(major_id), "
                   "schedules(day_of_week, start_time, end_time, beacon_id)")
           .eq("term_id", prev[0]["id"]).eq("is_active", True).order("code")
           .execute().data or [])
    copied = skipped = 0
    for c in old:
        if not (c.get("users") or {}).get("is_active"):
            skipped += 1
            continue
        new = (supabase_admin.table("courses").insert({
            "code": c["code"], "name": c["name"], "teacher_id": c["teacher_id"],
            "semester": c["semester"], "section": c.get("section") or "1",
            "major_id": c.get("major_id"), "term_id": term["id"], "is_active": True,
        }).execute().data or [])
        if not new:
            continue
        new_id = new[0]["id"]
        _set_shared_majors([new_id], [m["major_id"] for m in (c.get("course_majors") or [])])
        slots = [{"course_id": new_id, **s} for s in (c.get("schedules") or [])]
        if slots:
            supabase_admin.table("schedules").insert(slots).execute()
        copied += 1
    return len(attached), copied, skipped, source


# ─── Scan log (Phase 23, 2026-12-02) ──────────────────────────

SCAN_LOG_LIMIT = 1000     # rows shown for one day


def _scan_day(raw, today):
    """The Thai calendar day asked for (YYYY-MM-DD), or today."""
    from datetime import date
    try:
        return date.fromisoformat(raw) if raw else today
    except ValueError:
        return today


@admin_bp.route("/scan-logs")
@login_required
@role_required("admin")
def scan_logs():
    """Every search for the room board the student app reported, one day at a time."""
    from datetime import datetime, time, timedelta, timezone
    from app.services import scan_log
    thai = timezone(timedelta(hours=7))
    day = _scan_day(request.args.get("date"), datetime.now(thai).date())
    q = (request.args.get("q") or "").strip()
    source = request.args.get("source") if request.args.get("source") in scan_log.SOURCES else ""
    start = datetime.combine(day, time(0), thai)
    rows, error = [], None
    try:
        query = (supabase_admin.table("scan_logs")
                 .select("created_at, source, result, ms, detail, users(full_name, student_id),"
                         " sessions(start_time, courses(code, section))")
                 .gte("created_at", start.isoformat())
                 .lt("created_at", (start + timedelta(days=1)).isoformat()))
        if source:
            query = query.eq("source", source)
        rows = query.order("created_at", desc=True).limit(SCAN_LOG_LIMIT).execute().data or []
    except Exception as e:
        _log.warning("[SCAN_LOG] read failed: %s", type(e).__name__)
        error = "อ่านบันทึกการสแกนไม่ได้ ลองโหลดหน้าใหม่"
    if q:
        rows = [r for r in rows if q in ((r.get("users") or {}).get("student_id") or "")]
    counts = {}
    for r in rows:
        counts[r["result"]] = counts.get(r["result"], 0) + 1
    summary = [(key, scan_log.RESULT_TH[key], counts[key]) for key in scan_log.RESULTS if key in counts]
    return render_template("admin/scan_logs.html", rows=rows, summary=summary, day=day.isoformat(),
                           q=q, source=source, error=error, full=len(rows) >= SCAN_LOG_LIMIT,
                           source_th=scan_log.SOURCE_TH, result_th=scan_log.RESULT_TH)


# ─── Signal survey (Phase 24, 2026-12-02, one-off test of room 6601) ───

@admin_bp.route("/signal-survey")
@login_required
@role_required("admin")
def signal_survey():
    """Floor plan of the test room: tap a seat and the phone listens for the boards there."""
    from app.services import signal_survey as survey
    return render_template("admin/signal_survey.html", points=survey.POINTS,
                           boards=survey.board_positions(current_app.instance_path), first_boards=survey.BOARDS,
                           results=survey.latest(current_app.instance_path), room=survey.ROOM,
                           scan_ms=survey.SCAN_MS, fast_ms=survey.FAST_MS,
                           image_w=survey.IMAGE_W, image_h=survey.IMAGE_H,
                           scan_choices=survey.SCAN_CHOICES, tx_levels=survey.TX_LEVELS,
                           key_points=survey.KEY_POINTS, rounds=survey.rounds(current_app.instance_path))


@admin_bp.route("/signal-survey/export.csv")
@login_required
@role_required("admin")
def signal_survey_export():
    """CSV of one round or all of them (?round=all); ?samples=1 gives one row per RSSI sample."""
    from app.services import signal_survey as survey
    available = survey.rounds(current_app.instance_path)
    wanted = request.args.get("round", survey.FILE)
    names = available if wanted == "all" else [n for n in available if n == wanted]
    if not names:
        return jsonify({"error": "no such round"}), 404
    samples = request.args.get("samples") == "1"
    body = survey.export_csv(current_app.instance_path, names, samples=samples)
    stem = "all" if wanted == "all" else wanted.rsplit(".", 1)[0]
    resp = make_response("﻿" + body)   # BOM: Excel opens the Thai text correctly
    resp.headers["Content-Type"] = "text/csv; charset=utf-8"
    resp.headers["Content-Disposition"] = (
        f'attachment; filename="{stem}{"-samples" if samples else ""}.csv"')
    return resp


@admin_bp.route("/signal-survey/result", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect
def signal_survey_result():
    from app.services import signal_survey as survey
    row = survey.clean(request.get_json(silent=True))
    if row is None:
        return jsonify({"error": "bad report"}), 400
    try:
        row["board_xy"] = survey.board_xy(current_app.instance_path)
        survey.append(current_app.instance_path, row)
    except OSError as e:
        _log.warning("[SURVEY] write failed: %s", type(e).__name__)
        return jsonify({"error": "save failed"}), 500
    return jsonify(row)


@admin_bp.route("/signal-survey/delete", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect
def signal_survey_delete():
    """Take one point's result off the plan, e.g. after tapping the wrong seat."""
    from app.services import signal_survey as survey
    row = survey.deleted((request.get_json(silent=True) or {}).get("point"))
    if row is None:
        return jsonify({"error": "bad point"}), 400
    try:
        survey.append(current_app.instance_path, row)
    except OSError as e:
        _log.warning("[SURVEY] write failed: %s", type(e).__name__)
        return jsonify({"error": "save failed"}), 500
    return jsonify(row)


@admin_bp.route("/signal-survey/board", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect
def signal_survey_board():
    """Move a board on the survey plan (Phase 30, 2026-12-04)."""
    from app.services import signal_survey as survey
    data = request.get_json(silent=True) or {}
    try:
        boards = survey.move_board(current_app.instance_path, data.get("id"), data.get("x"), data.get("y"))
    except OSError as e:
        _log.warning("[SURVEY] board write failed: %s", type(e).__name__)
        return jsonify({"error": "save failed"}), 500
    if boards is None:
        return jsonify({"error": "bad board"}), 400
    _log.info("[SURVEY] board %s moved to %s,%s by=%s", data.get("id"), data.get("x"), data.get("y"),
              session["user_id"])
    return jsonify({"boards": boards})


@admin_bp.route("/signal-survey/new-round", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect
def signal_survey_new_round():
    from app.services import signal_survey as survey
    return jsonify({"archived": survey.archive(current_app.instance_path)})


# ─── Biometrics ───────────────────────────────────────────────

@admin_bp.route("/biometrics")
@login_required
@role_required("admin")
def biometrics():
    from app.services import academic
    flt = academic.parse_filter(request.args)
    catalog_read = _reads.submit(academic.catalog)
    res = (
        supabase_admin.table("student_biometrics")
        .select("*, users(full_name, student_id, major_id, year_level)")
        .order("updated_at", desc=True)
        .execute()
    )
    records = res.data or []
    faculties, majors_by_id = catalog_read.result()
    academic.apply_years(records, key="users")
    # Filter before the photo URLs and enrollment reads, so they cover only shown rows.
    if academic.is_active(flt):
        records = [r for r in records if academic.matches(r.get("users"), flt, majors_by_id)]
    for r in records:
        r["academic"] = academic.label(r.get("users"), majors_by_id)
    user_ids = [r["user_id"] for r in records if r.get("user_id")]

    # Latest consent_logs entry per student (PDPA status column), read beside the v2 rows.
    def latest_consents():
        if not user_ids:
            return {}
        rows = (
            supabase_admin.table("consent_logs")
            .select("user_id, consent_given, consent_version, created_at")
            .in_("user_id", user_ids)
            .eq("consent_type", "biometric_enrollment")
            .order("created_at", desc=True)
            .execute()
            .data or []
        )
        latest = {}
        for row in rows:   # newest first: keep only the latest row per user_id
            latest.setdefault(row["user_id"], row)
        return latest
    consent_read = _reads.submit(latest_consents)

    # Face stack v2 enrollments (the ones check-in uses) and their thumbnails.
    from app.services import face_engine
    active_model = face_engine.model_version()
    v2_map = _v2_enrollments(user_ids)

    # Signed URLs for the face images (1-hour expiry — bucket is private): one call for
    # all of them. One call per photo took 1.2 s of this page's 1.7 s (2026-11-10).
    legacy_paths = {r["face_image_url"] for r in records
                    if r.get("face_image_url") and not r["face_image_url"].startswith("http")}
    v2_paths = {v2["thumbnail_path"] for v2 in v2_map.values() if v2.get("thumbnail_path")}
    signed_urls = _signed_photo_urls(legacy_paths | v2_paths)
    for r in records:
        if r.get("face_image_url") in legacy_paths:
            r["face_image_url"] = signed_urls.get(r["face_image_url"])   # None when signing failed
        v2 = v2_map.get(r.get("user_id"))
        r["v2"] = v2
        r["v2_current"] = bool(v2 and v2.get("status") == "completed" and v2.get("model_version") == active_model)
        if v2 and v2.get("thumbnail_path"):
            r["face_image_url"] = signed_urls.get(v2["thumbnail_path"]) or r.get("face_image_url")

    try:
        consent_map = consent_read.result()
    except Exception:
        consent_map = {}  # Non-fatal — table may not exist yet in older envs

    return render_template("admin/biometrics.html", records=records, consent_map=consent_map,
                           faculties=faculties, flt=flt)


def _signed_photo_urls(paths):
    """path -> signed URL (1 hour) for face-images objects; a path that fails is left out."""
    if not paths:
        return {}
    try:
        signed = supabase_admin.storage.from_("face-images").create_signed_urls(list(paths), 3600)
        return {item["path"]: item.get("signedURL") or item.get("signed_url")
                for item in signed if not item.get("error") and item.get("path")}
    except Exception:
        return {}


@admin_bp.route("/api/withdraw-biometrics/<student_id>", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect
def api_withdraw_biometrics(student_id):
    """PDPA withdrawal on a student's behalf: consent row, all face data and photos deleted."""
    from app.services.biometric_wipe import WipeError, wipe_on_behalf
    admin_id = session["user_id"]
    target = (supabase_admin.table("users").select("id, role").eq("id", student_id)
              .maybe_single().execute())
    if not (target and target.data and target.data.get("role") == "student"):
        return jsonify({"status": "error", "message": "ไม่พบนักศึกษา"}), 404
    try:
        deleted = wipe_on_behalf(supabase_admin, student_id, admin_id, consent_version="admin",
                                 ip=request.remote_addr or "unknown",
                                 user_agent=request.headers.get("User-Agent", ""))
    except WipeError as error:
        _log.error("withdraw_biometrics failed at %s for %s", error.step, student_id)
        return jsonify({"status": "error",
                        "message": f"ลบข้อมูลไม่สำเร็จ (ขั้น {error.step}) กรุณาลองใหม่"}), 500
    return jsonify({"status": "ok", "message": "ถอนความยินยอมและลบข้อมูลใบหน้าแล้ว", "deleted": deleted})


@admin_bp.route("/api/line-unlink/<user_id>", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect
def api_line_unlink(user_id):
    """Remove a student's LINE link (new phone or LINE account); pending link codes go too."""
    try:
        supabase_admin.table("users").update({"line_user_id": None}).eq("id", user_id).execute()
        supabase_admin.table("line_link_codes").delete().eq("user_id", user_id).execute()
    except Exception as error:
        _log.error("line_unlink failed: %s", type(error).__name__)
        return jsonify({"status": "error", "message": "ยกเลิกไม่สำเร็จ (ยังไม่ได้รัน migration LINE?) กรุณาลองใหม่"}), 500
    log_audit_event(supabase_admin, actor_id=session["user_id"], actor_role="admin",
                    event_type="line_unlinked", target_id=user_id)
    return jsonify({"status": "ok", "message": "ยกเลิกการเชื่อม LINE แล้ว"})


@admin_bp.route("/api/reset-enrollment/<student_id>", methods=["POST"])
@login_required
@role_required("admin")
@csrf_protect
def api_reset_enrollment(student_id):
    admin_id = session["user_id"]
    try:
        supabase_admin.table("student_biometrics").update({
            "enrollment_attempts":     0,
            "last_enrollment_attempt": None,
        }).eq("user_id", student_id).execute()

        log_audit_event(
            supabase_admin,
            actor_id=admin_id,
            actor_role="admin",
            event_type="reset_enrollment_attempts",
            target_id=student_id,
            new_value="0",
        )
        return jsonify({"status": "ok", "message": "รีเซ็ตจำนวนครั้งลงทะเบียนสำเร็จ"})
    except Exception as e:
        _log.error("reset_enrollment_attempts failed: %s", type(e).__name__)
        return jsonify({"status": "error", "message": "รีเซ็ตไม่สำเร็จ กรุณาลองใหม่"}), 500
