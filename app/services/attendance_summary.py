"""How far each student is from the exam attendance rule, per course (2026-12-01).

The term's classes are the dates the course's weekly schedule falls on during the
term (same as the teacher's whole-term sheet). A past date with no class (holiday,
server down) is not counted. Present, late and leave (ลา) count as attended.
Below MIN_ATTENDANCE_PCT of the term's classes the student may not sit the exam.
"""
import math
from datetime import date, timedelta

from app.services.attendance_export import cell_code, local_date, read_all, term_dates

MIN_ATTENDANCE_PCT = 70
ATTENDED = ("present", "late", "excused")
THAI_DAYS = ["จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา."]
THAI_MONTHS = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
               "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]


def thai_short_date(d):
    return f"{THAI_DAYS[d.weekday()]} {d.day} {THAI_MONTHS[d.month - 1]} {(d.year + 543) % 100:02d}"


def course_summary(dates, by_date, marks, today, pct=MIN_ATTENDANCE_PCT):
    """Counts, the rule's verdict and one row per class date for one student in one course.

    dates: the term's class dates; by_date: {date: session}; marks: {session id: attendance row}.
    """
    classes = []
    counts = {"present": 0, "late": 0, "excused": 0, "absent": 0, "upcoming": 0}
    for d in dates:
        sess = by_date.get(d)
        code = cell_code(d, today, sess, marks.get(sess["id"]) if sess else None)
        if code:
            kind = code
        elif d >= today or (sess and sess.get("is_open")):
            kind = "upcoming"          # still to come, or open right now
        else:
            kind = "noclass"           # a past date with no class: not counted
        if kind in counts:
            counts[kind] += 1
        classes.append({"date": d, "label": thai_short_date(d), "kind": kind, "today": d == today})

    attended = sum(counts[k] for k in ATTENDED)
    total = attended + counts["absent"] + counts["upcoming"]
    need = math.ceil(total * pct / 100)
    absences_left = (total - need) - counts["absent"]   # how many more absences the rule allows
    if not total:
        verdict = ("none", "ยังไม่มีคาบในภาคเรียนนี้")
    elif attended >= need:
        verdict = ("ok", "ผ่านเกณฑ์แล้ว")
    elif absences_left < 0:
        verdict = ("fail", "ไม่มีสิทธิ์สอบ")
    elif absences_left == 0:
        verdict = ("edge", "ขาดอีกไม่ได้แล้ว")
    else:
        verdict = ("edge" if absences_left <= 2 else "fine", f"ขาดได้อีก {absences_left} ครั้ง")
    return {**counts, "attended": attended, "total": total, "need": need,
            "absences_left": absences_left, "verdict": verdict[0], "verdict_text": verdict[1],
            "pct_rule": pct, "classes": classes}


def student_overview(db, student_id, term, today, strict=False):
    """[{course, summary}] for every active course the student is enrolled in, by code.

    strict: only courses linked to this term (a look back at a past term)."""
    enrolled = read_all(lambda: db.table("course_enrollments")
                        .select("course_id, courses(id, code, name, section, is_active, semester, term_id)")
                        .eq("student_id", student_id).order("id"))
    from app.services.academic import in_term
    courses = [e["courses"] for e in enrolled
               if (e.get("courses") or {}).get("is_active") and in_term(e["courses"], term, strict)]
    if not courses:
        return []
    ids = [c["id"] for c in courses]
    start = date.fromisoformat(str(term["start_date"]))
    end = start + timedelta(weeks=int(term["weeks"]))
    weekdays = {}
    for s in read_all(lambda: db.table("schedules").select("course_id, day_of_week")
                      .in_("course_id", ids).order("id")):
        weekdays.setdefault(s["course_id"], set()).add(s["day_of_week"])
    by_course = {}
    for s in read_all(lambda: db.table("sessions").select("id, course_id, start_time, is_open")
                      .in_("course_id", ids)
                      .gte("start_time", f"{start.isoformat()}T00:00:00+07:00")
                      .lt("start_time", f"{end.isoformat()}T00:00:00+07:00").order("id")):
        by_course.setdefault(s["course_id"], {}).setdefault(local_date(s["start_time"]), s)
    session_ids = [s["id"] for days in by_course.values() for s in days.values()]
    marks = {}
    if session_ids:
        for a in read_all(lambda: db.table("attendance").select("session_id, status")
                          .eq("student_id", student_id).in_("session_id", session_ids).order("id")):
            marks[a["session_id"]] = a
    out = []
    for c in sorted(courses, key=lambda c: (c.get("code") or "", c.get("section") or "")):
        dates = term_dates(start, int(term["weeks"]), weekdays.get(c["id"], set()))
        out.append({"course": c, "summary": course_summary(dates, by_course.get(c["id"], {}), marks, today)})
    return out
