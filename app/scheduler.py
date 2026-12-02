"""
scheduler.py — Auto create/close sessions ตาม schedules table
รันทุก 1 นาที:
  - สร้าง session อัตโนมัติสำหรับทุก schedule ที่ตรงกับวันนี้ (ถ้ายังไม่มี)
  - เปิด session ตามกติกาใน app/services/class_open.py (อาจารย์กด หรือเปิดเองหลังเริ่ม 15 นาที)
  - ปิด session ถ้าเลยเวลาจบแล้ว
"""
import logging
from threading import Lock
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from apscheduler.schedulers.background import BackgroundScheduler

from app.services import class_open, class_plan, class_push

_log = logging.getLogger("smartcheck.scheduler")

TZ_THAI = ZoneInfo("Asia/Bangkok")

DAY_NAMES = ["จันทร์", "อังคาร", "พุธ", "พฤหัส", "ศุกร์", "เสาร์", "อาทิตย์"]

# Open sessions already warned about as unmatched (once per session per process).
_warned_unmatched = set()
_warned_bad_schedules = set()   # schedule ids already warned about (end before start)


def _get_supabase():
    from app import supabase_admin
    return supabase_admin


def _get_config():
    from app.config import Config
    return {k: getattr(Config, k) for k in dir(Config) if k.isupper()}


def _read_all(make_query):
    """Read a stable snapshot before closing rows (avoid skipping paged results)."""
    rows = []
    while True:
        # postgrest's range() appends offset/limit params, so each page needs a fresh builder.
        page = make_query().range(len(rows), len(rows) + 199).execute().data or []
        rows.extend(page)
        if len(page) < 200:
            return rows


def _scheduled_end(sess, schedules):
    opened = datetime.fromisoformat(sess["start_time"].replace("Z", "+00:00"))
    if opened.tzinfo is None:
        raise ValueError("Session start_time must include a timezone")
    opened = opened.astimezone(TZ_THAI)
    matches = []
    exact = []
    for sch in schedules:
        if sch["course_id"] != sess["course_id"] or sch["day_of_week"] != opened.weekday():
            continue
        start = datetime.combine(opened.date(), _parse_time(sch["start_time"]), TZ_THAI)
        end = datetime.combine(opened.date(), _parse_time(sch["end_time"]), TZ_THAI)
        # Automatic creation currently supports same-day schedules only.
        if end <= start:
            continue
        if opened == start:
            exact.append(end)
        if start <= opened < end:
            matches.append(end)
    # Exact occurrences take priority over overlapping windows. For ambiguous
    # manual starts, wait until every matching window has ended.
    return max(exact or matches, default=None)


def _close_expired_sessions(sb, now):
    schedules = _read_all(lambda: sb.table("schedules")
                          .select("id, course_id, day_of_week, start_time, end_time").order("id"))
    sessions = _read_all(lambda: sb.table("sessions")
                        .select("id, course_id, start_time, end_time, planned_end")
                        .eq("is_open", True).order("id"))
    unmatched = set()
    for sess in sessions:
        try:
            end = _scheduled_end(sess, schedules)
            if end is None and sess.get("planned_end"):
                # One-off session created by an admin: no weekly schedule, its own end.
                end = datetime.fromisoformat(sess["planned_end"].replace("Z", "+00:00"))
            if end is None:
                unmatched.add(sess["id"])
                if sess["id"] not in _warned_unmatched:
                    _log.warning("[SCHEDULER] No matching schedule for open session %s", sess["id"])
                continue
            if end <= now:
                sb.table("sessions").update({
                    "is_open": False,
                    "end_time": end.astimezone(timezone.utc).isoformat(),
                }).eq("id", sess["id"]).eq("is_open", True).eq("start_time", sess["start_time"]).execute()
        except Exception:
            _log.exception("[SCHEDULER] Could not close session %s", sess.get("id"))
    # Forget sessions that closed or now match a schedule, so a recurrence warns again.
    _warned_unmatched.clear()
    _warned_unmatched.update(unmatched)


def auto_manage_sessions():
    """One tick. Returns the titles of the sessions it created (an admin adding
    today's schedule runs a tick at once, so the class appears without waiting)."""
    opened = []   # sessions this tick opened by itself
    created_titles = []
    try:
        config    = _get_config()
        sb        = _get_supabase()
        now       = datetime.now(timezone.utc)
        local_now = now.astimezone(TZ_THAI)
        today_dow  = local_now.weekday()
        today_date = local_now.date().isoformat()

        # Recover missed closures even when the server was down for days.
        _close_expired_sessions(sb, now)

        # ─── ดึง schedules ที่ตรงกับวันนี้ ─────────────────────────────
        schedules = (
            sb.table("schedules")
            .select("*, courses(id, code, name, teacher_id, is_active, semester, term_id)")
            .eq("day_of_week", today_dow)
            .execute()
            .data or []
        )
        # Only the current term's courses get classes, and only while the term
        # runs (start_date + weeks); between terms there are none (2026-12-02).
        from app.services.academic import current_term, in_term, term_span
        term = current_term()
        if term:
            first, after = term_span(term)
            if not first <= local_now.date() < after:
                schedules = []

        # ดึง beacon แรกที่ active ไว้เป็น default
        beacons = sb.table("beacons").select("id").eq("is_active", True).limit(1).execute().data or []
        default_beacon_id = beacons[0]["id"] if beacons else None

        for sch in schedules:
            course = sch.get("courses") or {}
            if not course.get("is_active") or not in_term(course, term):
                continue

            course_id  = course["id"]
            sch_start  = sch["start_time"][:5]   # "HH:MM"
            sch_end    = sch["end_time"][:5]
            start_time = _parse_time(sch_start)
            end_time   = _parse_time(sch_end)
            if sch_end <= sch_start:
                # A bad row (end before start) can never make a class; skip it so the
                # other courses still get theirs (2026-12-01: 20:34-13:34 stopped the tick).
                if sch.get("id") not in _warned_bad_schedules:
                    _warned_bad_schedules.add(sch.get("id"))
                    _log.warning(f"[SCHEDULER] Skipped {course.get('code')} {sch_start}–{sch_end}: ends before it starts")
                continue

            # ─── Auto-create: สร้าง session ถ้ายังไม่มีของวันนี้ช่วงนี้ ──
            # คำนวณช่วงเวลาของ schedule เป็น UTC เพื่อ query
            sched_start_dt = local_now.replace(
                hour=start_time.hour, minute=start_time.minute,
                second=0, microsecond=0,
            ).astimezone(timezone.utc)
            sched_end_dt = local_now.replace(
                hour=end_time.hour, minute=end_time.minute,
                second=0, microsecond=0,
            ).astimezone(timezone.utc)
            existing = (
                sb.table("sessions")
                .select("*")   # opened_at exists only after migration 20261103
                .eq("course_id", course_id)
                .eq("start_time", sched_start_dt.isoformat())
                .execute()
                .data or []
            )
            beacon_id_to_use = sch.get("beacon_id") or default_beacon_id
            if not existing and beacon_id_to_use:
                day_name  = DAY_NAMES[today_dow]
                title     = f"{course['code']} {day_name} {today_date} ({sch_start}–{sch_end})"
                fields, auto_opened = class_open.scheduled_state({}, sched_start_dt, sched_end_dt, now, config)
                try:
                    created = sb.table("sessions").insert({
                        "course_id":  course_id,
                        "beacon_id":  beacon_id_to_use,
                        "title":      title,
                        "start_time": sched_start_dt.isoformat(),
                        # The class keeps its own end: if the schedule row is deleted
                        # or changed later, it still closes on time (2026-12-01: a
                        # deleted schedule left its open class open for good).
                        "planned_end": sched_end_dt.isoformat(),
                        **fields,
                    }).execute().data or []
                    _log.info(f"[SCHEDULER] Auto-created: {title}")
                    created_titles.append(title)
                    if auto_opened:
                        opened.extend(row["id"] for row in created)
                except Exception as insert_err:
                    err_str = str(insert_err)
                    if "23505" in err_str or "duplicate" in err_str.lower() or "unique" in err_str.lower():
                        # F-10: UNIQUE(course_id, start_time) already rejected this —
                        # expected/normal when another scheduler instance (or a
                        # concurrent manual create) won the race this tick, not an error.
                        _log.info(f"[SCHEDULER] Auto-create skipped (already exists): {title}")
                    else:
                        # One failed class must not stop the other courses' classes.
                        _log.error(f"[SCHEDULER] Auto-create failed: {title}: {insert_err}")
                        continue

            # Each occurrence follows its own schedule, including adjacent classes.
            for sess in existing:
                fields, auto_opened = class_open.scheduled_state(sess, sched_start_dt, sched_end_dt, now, config)
                if auto_opened and class_plan.everyone_marked(sb, {**sess, "course_id": course_id}):
                    # The teacher marked the whole class ahead (away on duty): no class to
                    # open and nothing to notify. It still closes at its end as usual.
                    continue
                changes = {k: v for k, v in fields.items() if sess.get(k) != v}
                if not changes:
                    continue
                query = sb.table("sessions").update(changes).eq("id", sess["id"])
                if class_open.teacher_mode(config) and not sess.get("opened_at") and now < sched_end_dt:
                    # The teacher may press "open" between our read and this write.
                    query = query.is_("opened_at", "null")
                updated = query.execute().data or []
                if auto_opened and updated:
                    _log.info(f"[SCHEDULER] Auto-opened (no teacher press): {sess['id']}")
                    opened.extend(row["id"] for row in updated)

    except Exception as e:
        _log.error(f"[SCHEDULER] Error: {e}", exc_info=True)

    # Notifications after the sessions are right; a failure here must not stop the above.
    try:
        for session_id in opened:
            class_push.class_opened(session_id, now, config["CLASS_ON_TIME_MINUTES"], config)
        class_push.catch_up(config, now)
    except Exception as e:
        _log.error(f"[SCHEDULER] Push error: {e}", exc_info=True)
    return created_titles


def _parse_time(time_str: str):
    """แปลง 'HH:MM:SS' หรือ 'HH:MM' เป็น time object"""
    from datetime import time
    parts = time_str.split(":")
    return time(int(parts[0]), int(parts[1]))


def keep_alive():
    """Ping Supabase ทุก 3 นาที เพื่อป้องกัน HTTP/2 idle connection timeout"""
    try:
        _get_supabase().table("beacons").select("id").limit(1).execute()
    except Exception:
        from app import _refresh_clients
        _refresh_clients()
        _log.info("[KEEP-ALIVE] Reconnected to Supabase")


def start_scheduler(app):
    scheduler = BackgroundScheduler(timezone="Asia/Bangkok")
    scheduler.add_job(auto_manage_sessions, "interval", minutes=1, id="session_manager")
    scheduler.add_job(keep_alive, "interval", minutes=3, id="keep_alive")
    start_lock = Lock()

    @app.before_request
    def ensure_scheduler_started():
        # Only the serving process receives requests. Debug mode alone cannot
        # tell whether a reloader is enabled (e.g. flask run --no-reload).
        # Defer startup so the reloader supervisor never starts a second job.
        with start_lock:
            if not scheduler.running:
                # The first request may arrive long after app creation. Set the
                # initial run here so APScheduler does not discard it as late.
                scheduler.get_job("session_manager").modify(next_run_time=datetime.now(timezone.utc))
                scheduler.start()
                _log.info("[SCHEDULER] Started — checking every minute")

    return scheduler
