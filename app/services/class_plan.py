"""Classes still to come this term, and marking them ahead (2026-12-01).

A teacher away on official duty can mark the whole class before the day. A future
class has no session row until the scheduler creates it on the day, so marking
ahead creates the row early (same start, planned end, room and title the scheduler
would use). On the day, a class where every enrolled student already has a status
is not opened by itself and sends no notification (see everyone_marked).
"""
from datetime import date, datetime, time, timedelta, timezone

from app.services.attendance_export import TZ, local_date, read_all, term_dates
from app.services.attendance_summary import thai_short_date

DAY_NAMES = ["จันทร์", "อังคาร", "พุธ", "พฤหัส", "ศุกร์", "เสาร์", "อาทิตย์"]


def _hm(text):
    h, m = str(text).split(":")[:2]
    return time(int(h), int(m))


def class_times(day, sch):
    """(start, end) in UTC for a schedule row on a Bangkok date."""
    start = datetime.combine(day, _hm(sch["start_time"]), TZ).astimezone(timezone.utc)
    end = datetime.combine(day, _hm(sch["end_time"]), TZ).astimezone(timezone.utc)
    return start, end


def title_for(course, day, sch):
    """The title the scheduler gives the class (scheduler.auto_manage_sessions)."""
    return (f"{course['code']} {DAY_NAMES[day.weekday()]} {day.isoformat()} "
            f"({str(sch['start_time'])[:5]}–{str(sch['end_time'])[:5]})")


def upcoming(db, courses, term, today):
    """Every class after today until the term ends, soonest first, for these courses.

    Each row: date, label, course, schedule, start/end text, room, session_id (if made
    already), marked (students with a status) and enrolled.
    """
    if not courses or not term:
        return []
    # Only courses of this term's semester have classes in it (2026-12-02).
    from app.services.academic import in_semester, term_semester
    semester = term_semester(term.get("name"))
    courses = [c for c in courses if in_semester(c, semester)]
    if not courses:
        return []
    ids = [c["id"] for c in courses]
    by_id = {c["id"]: c for c in courses}
    start = date.fromisoformat(str(term["start_date"]))
    end = start + timedelta(weeks=int(term["weeks"]))
    schedules = read_all(lambda: db.table("schedules")
                         .select("id, course_id, day_of_week, start_time, end_time, beacon_id, beacons(room_name)")
                         .in_("course_id", ids).order("id"))
    tomorrow = today + timedelta(days=1)
    sessions = read_all(lambda: db.table("sessions").select("id, course_id, start_time")
                        .in_("course_id", ids)
                        .gte("start_time", f"{tomorrow.isoformat()}T00:00:00+07:00")
                        .lt("start_time", f"{end.isoformat()}T00:00:00+07:00").order("id"))
    made = {(s["course_id"], s["start_time"][:16]): s["id"] for s in sessions}
    marked = {}
    if sessions:
        for a in read_all(lambda: db.table("attendance").select("session_id")
                          .in_("session_id", [s["id"] for s in sessions]).order("id")):
            marked[a["session_id"]] = marked.get(a["session_id"], 0) + 1
    enrolled = {}
    for e in read_all(lambda: db.table("course_enrollments").select("course_id")
                      .in_("course_id", ids).order("id")):
        enrolled[e["course_id"]] = enrolled.get(e["course_id"], 0) + 1

    rows = []
    for sch in schedules:
        course = by_id[sch["course_id"]]
        for day in term_dates(start, int(term["weeks"]), {sch["day_of_week"]}):
            if day <= today:
                continue
            begin, _ = class_times(day, sch)
            # start_time comes back as "2026-12-08T02:00:00+00:00"; compare to the minute.
            sid = made.get((course["id"], begin.isoformat()[:16]))
            rows.append({"date": day, "label": thai_short_date(day), "course": course, "schedule": sch,
                         "start": str(sch["start_time"])[:5], "end": str(sch["end_time"])[:5],
                         "room": (sch.get("beacons") or {}).get("room_name"),
                         "session_id": sid, "marked": marked.get(sid, 0) if sid else 0,
                         "enrolled": enrolled.get(course["id"], 0)})
    rows.sort(key=lambda r: (r["date"], r["start"], r["course"].get("code") or ""))
    return rows


def make_session(db, course, sch, day, default_beacon_id=None):
    """The session row for this class on this day, created now if it does not exist yet."""
    begin, finish = class_times(day, sch)
    found = (db.table("sessions").select("id").eq("course_id", course["id"])
             .eq("start_time", begin.isoformat()).limit(1).execute().data or [])
    if found:
        return found[0]["id"]
    try:
        created = db.table("sessions").insert({
            "course_id": course["id"], "beacon_id": sch.get("beacon_id") or default_beacon_id,
            "title": title_for(course, day, sch), "start_time": begin.isoformat(),
            "planned_end": finish.isoformat(), "is_open": False,
        }).execute().data or []
    except Exception as err:   # the scheduler made it at the same moment (unique course+start)
        if "23505" not in str(err) and "duplicate" not in str(err).lower():
            raise
        created = []
    if created:
        return created[0]["id"]
    again = (db.table("sessions").select("id").eq("course_id", course["id"])
             .eq("start_time", begin.isoformat()).limit(1).execute().data or [])
    return again[0]["id"] if again else None


def everyone_marked(db, sess):
    """True when every student enrolled in the session's course already has a status."""
    enrolled = read_all(lambda: db.table("course_enrollments").select("student_id")
                        .eq("course_id", sess["course_id"]).order("id"))
    if not enrolled:
        return False
    marked = {a["student_id"] for a in read_all(lambda: db.table("attendance").select("student_id")
                                                 .eq("session_id", sess["id"]).order("id"))}
    return all(e["student_id"] in marked for e in enrolled)


def is_ahead(sess, now):
    """A class that has not started and was never opened or closed: it can be marked ahead."""
    if sess.get("is_open") or sess.get("end_time") or not sess.get("start_time"):
        return False
    start = datetime.fromisoformat(sess["start_time"].replace("Z", "+00:00"))
    return local_date(sess["start_time"]) > now.astimezone(TZ).date() or start > now
