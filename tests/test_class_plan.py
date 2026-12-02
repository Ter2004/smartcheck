"""Marking a future class ahead when the teacher is away on duty (2026-12-01)."""
import unittest
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flask import Flask

import app
from app.services import academic as _academic
from app import scheduler
from app.routes import teacher
from app.services import class_plan


class Table:
    """Enough of the PostgREST builder for these reads and writes."""

    def __init__(self, db, name):
        self.db, self.name, self.filters, self.change, self.row = db, name, [], None, None

    def select(self, *_):
        return self

    def order(self, *_, **__):
        return self

    def eq(self, key, value):
        self.filters.append(lambda r: r.get(key) == value)
        return self

    def in_(self, key, values):
        self.filters.append(lambda r: r.get(key) in values)
        return self

    def gte(self, key, value):
        self.filters.append(lambda r: r.get(key, "") >= value[:10])
        return self

    def lt(self, key, value):
        self.filters.append(lambda r: r.get(key, "") < value[:10])
        return self

    def is_(self, key, _):
        return self.eq(key, None)

    def limit(self, _):
        return self

    def range(self, start, end):
        self.bounds = (start, end)
        return self

    def maybe_single(self):
        self.single = True
        return self

    def update(self, change):
        self.change = change
        return self

    def insert(self, row):
        self.row = row
        return self

    def execute(self):
        rows = self.db.rows.setdefault(self.name, [])
        if self.row is not None:
            new = self.row if isinstance(self.row, list) else [self.row]
            for r in new:
                rows.append(dict(r, id=r.get("id") or f"{self.name}{len(rows)}"))
            return SimpleNamespace(data=rows[-len(new):])
        hits = [r for r in rows if all(f(r) for f in self.filters)]
        if self.change is not None:
            for r in hits:
                r.update(self.change)
        if getattr(self, "single", False):
            return SimpleNamespace(data=hits[0] if hits else None)
        lo, hi = getattr(self, "bounds", (0, 999))
        return SimpleNamespace(data=hits[lo:hi + 1])


class DB:
    def __init__(self, **rows):
        self.rows = rows

    def table(self, name):
        return Table(self, name)


COURSE = {"id": "c1", "code": "TEST2", "name": "Test class 2", "teacher_id": "t1", "is_active": True}
TUE = {"id": "sch1", "course_id": "c1", "day_of_week": 1, "start_time": "09:00:00", "end_time": "12:00:00",
       "beacon_id": "b1", "beacons": {"room_name": "ห้อง TEST-101"}}
TERM = {"name": "2/2569", "start_date": "2026-11-17", "weeks": 4}   # Tuesdays 17, 24 Nov, 1, 8 Dec
ENROLLED = [{"course_id": "c1", "student_id": s} for s in ("s1", "s2", "s3")]


def db(**extra):
    return DB(schedules=[TUE], course_enrollments=list(ENROLLED), courses=[COURSE],
              beacons=[{"id": "b1", "is_active": True}], **extra)


class UpcomingTests(unittest.TestCase):
    def test_lists_only_classes_after_today_until_the_term_ends(self):
        rows = class_plan.upcoming(db(sessions=[], attendance=[]), [COURSE], TERM, date(2026, 11, 24))
        self.assertEqual([r["date"] for r in rows], [date(2026, 12, 1), date(2026, 12, 8)])
        self.assertEqual((rows[0]["start"], rows[0]["end"], rows[0]["room"]), ("09:00", "12:00", "ห้อง TEST-101"))
        self.assertEqual((rows[0]["session_id"], rows[0]["enrolled"]), (None, 3))

    def test_a_class_made_ahead_shows_how_many_are_marked(self):
        sess = {"id": "x", "course_id": "c1", "start_time": "2026-12-08T02:00:00+00:00"}
        rows = class_plan.upcoming(db(sessions=[sess], attendance=[{"session_id": "x"}] * 2),
                                   [COURSE], TERM, date(2026, 11, 24))
        self.assertEqual((rows[1]["session_id"], rows[1]["marked"]), ("x", 2))

    def test_no_term_means_no_list(self):
        self.assertEqual(class_plan.upcoming(db(), [COURSE], None, date(2026, 11, 24)), [])


class MakeSessionTests(unittest.TestCase):
    def test_creates_the_row_the_scheduler_would_and_reuses_it(self):
        d = db(sessions=[])
        first = class_plan.make_session(d, COURSE, TUE, date(2026, 12, 8))
        again = class_plan.make_session(d, COURSE, TUE, date(2026, 12, 8))
        self.assertEqual(first, again)
        row = d.rows["sessions"][0]
        self.assertEqual(row["start_time"], "2026-12-08T02:00:00+00:00")
        self.assertEqual(row["planned_end"], "2026-12-08T05:00:00+00:00")
        self.assertEqual(row["title"], "TEST2 อังคาร 2026-12-08 (09:00–12:00)")
        self.assertFalse(row["is_open"])


class AheadRuleTests(unittest.TestCase):
    NOW = datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)   # Tue 10:00 Bangkok

    def test_only_a_class_not_started_and_never_opened(self):
        future = {"start_time": "2026-12-08T02:00:00+00:00", "is_open": False, "end_time": None}
        self.assertTrue(class_plan.is_ahead(future, self.NOW))
        self.assertFalse(class_plan.is_ahead(dict(future, is_open=True), self.NOW))
        self.assertFalse(class_plan.is_ahead(dict(future, end_time="x"), self.NOW))
        later_today = {"start_time": "2026-12-01T06:00:00+00:00", "is_open": False, "end_time": None}
        self.assertTrue(class_plan.is_ahead(later_today, self.NOW))
        started = {"start_time": "2026-12-01T02:00:00+00:00", "is_open": False, "end_time": None}
        self.assertFalse(class_plan.is_ahead(started, self.NOW))

    def test_everyone_marked(self):
        sess = {"id": "x", "course_id": "c1"}
        some = db(attendance=[{"session_id": "x", "student_id": "s1"}])
        self.assertFalse(class_plan.everyone_marked(some, sess))
        all_ = db(attendance=[{"session_id": "x", "student_id": s} for s in ("s1", "s2", "s3")])
        self.assertTrue(class_plan.everyone_marked(all_, sess))


class SchedulerSkipsTests(unittest.TestCase):
    """On the day, a class everyone was marked for ahead is not opened and nobody is notified."""

    def tick(self, attendance):
        sess = {"id": "x", "course_id": "c1", "start_time": "2026-12-08T02:00:00+00:00",
                "is_open": False, "end_time": None, "planned_end": "2026-12-08T05:00:00+00:00"}
        d = db(sessions=[sess], attendance=attendance)
        d.rows["schedules"] = [dict(TUE, courses=COURSE)]
        config = {"SESSION_OPEN_MODE": "teacher", "CLASS_ON_TIME_MINUTES": 5,
                  "CLASS_AUTO_OPEN_AFTER_MINUTES": 15, "CLASS_EARLY_OPEN_MINUTES": 15}
        with patch.object(scheduler, "_get_supabase", return_value=d), patch.object(_academic, 'current_term', return_value=None), \
                patch.object(scheduler, "_get_config", return_value=config), \
                patch.object(scheduler, "class_push") as push, \
                patch.object(scheduler, "datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 12, 8, 2, 20, tzinfo=timezone.utc)   # 09:20, past auto-open
            scheduler.auto_manage_sessions()
        return sess, push

    def test_marked_ahead_stays_closed_and_silent(self):
        sess, push = self.tick([{"session_id": "x", "student_id": s} for s in ("s1", "s2", "s3")])
        self.assertFalse(sess["is_open"])
        push.class_opened.assert_not_called()

    def test_partly_marked_still_opens_by_itself(self):
        sess, push = self.tick([{"session_id": "x", "student_id": "s1"}])
        self.assertTrue(sess["is_open"])
        push.class_opened.assert_called_once()


class MarkAllRouteTests(unittest.TestCase):
    def setUp(self):
        self.web = Flask(__name__)
        self.web.config.update(SECRET_KEY="t", RATELIMIT_ENABLED=False)
        app.limiter.init_app(self.web)
        self.web.register_blueprint(teacher.teacher_bp, url_prefix="/teacher")
        self.client = self.web.test_client()
        with self.client.session_transaction() as s:
            s.update(user_id="t1", user_role="teacher", csrf_token="c")
        self.sess = {"id": "x", "course_id": "c1", "start_time": "2026-12-08T02:00:00+00:00",
                     "is_open": False, "end_time": None, "courses": {"code": "TEST2", "teacher_id": "t1"}}
        self.db = db(sessions=[self.sess], attendance=[{"session_id": "x", "student_id": "s2", "status": "absent"}])
        for target, value in [("supabase_admin", self.db), ("log_audit_event", Mock()),
                              ("_now", lambda: datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc))]:
            p = patch.object(teacher, target, value)
            p.start()
            self.addCleanup(p.stop)

    def test_marks_only_students_without_a_status(self):
        r = self.client.post("/teacher/session/x/mark-all", data={"csrf_token": "c", "reason": "ไปราชการ"})
        self.assertEqual(r.status_code, 302)
        rows = {a["student_id"]: a for a in self.db.rows["attendance"]}
        self.assertEqual(rows["s1"]["status"], "present")
        self.assertEqual(rows["s3"]["override_reason"], "ไปราชการ")
        self.assertEqual(rows["s2"]["status"], "absent")   # the teacher's own choice stays

    def test_refused_once_the_class_has_started(self):
        self.sess["is_open"] = True
        self.client.post("/teacher/session/x/mark-all", data={"csrf_token": "c"})
        self.assertEqual(len(self.db.rows["attendance"]), 1)

    def test_other_teachers_class_is_refused(self):
        self.sess["courses"]["teacher_id"] = "someone-else"
        self.client.post("/teacher/session/x/mark-all", data={"csrf_token": "c"})
        self.assertEqual(len(self.db.rows["attendance"]), 1)

    def test_make_ahead_checks_the_day(self):
        with patch.object(teacher, "datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 12, 1, 10, 0)
            bad = self.client.post("/teacher/course/c1/ahead", data={"csrf_token": "c", "schedule_id": "sch1",
                                                                     "date": "2026-12-09"})   # a Wednesday
            ok = self.client.post("/teacher/course/c1/ahead", data={"csrf_token": "c", "schedule_id": "sch1",
                                                                    "date": "2026-12-15"})
        self.assertTrue(bad.location.endswith("/teacher/dashboard"))
        self.assertIn("/teacher/session/", ok.location)


if __name__ == "__main__":
    unittest.main()
