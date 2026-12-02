"""Teacher opens the class: on-time window, automatic open after 15 minutes, present/late."""
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flask import Flask

import app
from app import scheduler
from app.routes import teacher
from app.services import class_open

CONFIG = {"SESSION_OPEN_MODE": "teacher", "CLASS_ON_TIME_MINUTES": 5, "CLASS_ON_TIME_MAX_MINUTES": 60,
          "CLASS_AUTO_OPEN_AFTER_MINUTES": 15, "CLASS_EARLY_OPEN_MINUTES": 15}
START = datetime(2026, 11, 3, 1, 0, tzinfo=timezone.utc)    # 08:00 Bangkok
END = START + timedelta(hours=3)


def at(minutes):
    return START + timedelta(minutes=minutes)


class ScheduledStateTests(unittest.TestCase):
    def state(self, sess, minutes, **config):
        return class_open.scheduled_state(sess, START, END, at(minutes), {**CONFIG, **config})

    def test_waits_for_the_teacher_until_fifteen_minutes_after_the_start(self):
        for minutes in (-20, 0, 14):
            with self.subTest(minutes=minutes):
                self.assertEqual(self.state({}, minutes), ({"is_open": False, "end_time": None}, False))

    def test_opens_by_itself_after_fifteen_minutes_with_the_default_window(self):
        fields, auto = self.state({}, 15)
        self.assertTrue(auto)
        self.assertEqual(fields, {"is_open": True, "end_time": None,
                                  "opened_at": at(15).isoformat(), "present_minutes": 5})

    def test_a_class_the_teacher_opened_stays_open_until_the_end(self):
        opened = {"is_open": True, "opened_at": at(-10).isoformat()}
        self.assertEqual(self.state(opened, 1), ({"is_open": True, "end_time": None}, False))
        self.assertEqual(self.state(opened, 180), ({"is_open": False, "end_time": END.isoformat()}, False))

    def test_a_class_open_from_before_this_mode_is_not_closed(self):
        self.assertEqual(self.state({"is_open": True}, 3), ({"is_open": True, "end_time": None}, False))

    def test_a_class_the_teacher_closed_early_stays_closed(self):
        closed = {"is_open": False, "opened_at": at(-10).isoformat(), "end_time": at(30).isoformat()}
        for minutes in (31, 60, 180, 200):   # before and after the scheduled end
            with self.subTest(minutes=minutes):
                self.assertEqual(self.state(closed, minutes),
                                 ({"is_open": False, "end_time": at(30).isoformat()}, False))
        self.assertEqual(self.state(closed, 60, SESSION_OPEN_MODE="schedule")[0]["is_open"], False)

    def test_schedule_mode_keeps_the_old_rule(self):
        for minutes, is_open in [(-1, False), (0, True), (179, True), (180, False)]:
            with self.subTest(minutes=minutes):
                fields, auto = self.state({}, minutes, SESSION_OPEN_MODE="schedule")
                self.assertEqual(fields["is_open"], is_open)
                self.assertNotIn("opened_at", fields)
                self.assertFalse(auto)


class StatusTests(unittest.TestCase):
    def test_on_time_inside_the_window_late_after_it(self):
        sess = {"start_time": START.isoformat(), "opened_at": at(-5).isoformat(), "present_minutes": 10}
        self.assertEqual(class_open.checkin_status(sess, at(5), CONFIG), "present")
        self.assertEqual(class_open.checkin_status(sess, at(5) + timedelta(seconds=1), CONFIG), "late")

    def test_missing_window_uses_the_default(self):
        sess = {"start_time": START.isoformat(), "opened_at": at(20).isoformat(), "present_minutes": None}
        self.assertEqual(class_open.checkin_status(sess, at(25), CONFIG), "present")
        self.assertEqual(class_open.checkin_status(sess, at(26), CONFIG), "late")

    def test_sessions_without_opened_at_keep_the_fifteen_minute_rule(self):
        sess = {"start_time": START.isoformat()}
        self.assertEqual(class_open.checkin_status(sess, at(15), CONFIG), "present")
        self.assertEqual(class_open.checkin_status(sess, at(16), CONFIG), "late")


class RefusalTests(unittest.TestCase):
    def sess(self, **fields):
        return {"start_time": START.isoformat(), "is_open": False, "end_time": None, **fields}

    def test_opening_window(self):
        self.assertIsNotNone(class_open.open_refusal(self.sess(), at(-16), CONFIG))
        self.assertIsNone(class_open.open_refusal(self.sess(), at(-15), CONFIG))
        self.assertIsNone(class_open.open_refusal(self.sess(), at(60), CONFIG))
        self.assertIsNotNone(class_open.open_refusal(self.sess(), at(13 * 60), CONFIG))

    def test_open_or_finished_classes_are_refused(self):
        self.assertEqual(class_open.open_refusal(self.sess(is_open=True), at(0), CONFIG), "คาบนี้เปิดอยู่แล้ว")
        self.assertEqual(class_open.open_refusal(self.sess(end_time=END.isoformat()), at(0), CONFIG),
                         "คาบนี้จบไปแล้ว")

    def test_minutes(self):
        for text, minutes in [("5", 5), (" 1 ", 1), ("60", 60), ("0", None), ("61", None), ("x", None), (None, None)]:
            with self.subTest(text=text):
                self.assertEqual(class_open.parse_minutes(text, CONFIG), minutes)


class SchedulerTickTests(unittest.TestCase):
    """auto_manage_sessions in teacher mode: create closed, open by itself only after 15 minutes."""

    def tick(self, minutes, existing):
        db = Mock()
        self.queries = []

        def table(name):
            q = Mock()
            for method in ["select", "eq", "limit", "insert", "update", "is_", "order", "range"]:
                getattr(q, method).return_value = q
            data = {"schedules": getattr(self, "schedules", None) or
                                 [dict(course_id="c", day_of_week=1, start_time="08:00:00", end_time="11:00:00",
                                       courses=dict(id="c", code="T1", name="T", is_active=True))],
                    "beacons": [dict(id="b")],
                    # nobody marked ahead (class_plan.everyone_marked)
                    "course_enrollments": [], "attendance": []}.get(name, existing)
            q.execute.return_value = SimpleNamespace(data=data)
            if name == "sessions" and getattr(self, "insert_hook", None):
                q.insert.side_effect = lambda row, q=q: self.insert_hook(row) or q
            self.queries.append((name, q))
            return q
        db.table.side_effect = table
        from app.services import academic
        with patch.object(scheduler, "_close_expired_sessions"), \
                patch.object(academic, "current_term", return_value=getattr(self, "term", None)), \
                patch.object(scheduler, "_get_config", return_value=CONFIG), \
                patch.object(scheduler, "_get_supabase", return_value=db), \
                patch.object(scheduler, "datetime") as clock:
            clock.now.return_value = at(minutes)
            scheduler.auto_manage_sessions()

    def written(self, method):
        return [(getattr(q, method).call_args.args[0], q) for name, q in self.queries
                if name == "sessions" and getattr(q, method).called]

    def test_created_closed_before_the_teacher_presses(self):
        self.tick(0, existing=[])
        (row, _), = self.written("insert")
        self.assertFalse(row["is_open"])
        self.assertNotIn("opened_at", row)

    def test_opened_by_itself_after_fifteen_minutes_only_if_still_unopened(self):
        self.tick(15, existing=[dict(id="s", is_open=False, end_time=None, opened_at=None)])
        (changes, query), = self.written("update")
        self.assertEqual(changes["is_open"], True)
        self.assertEqual(changes["present_minutes"], 5)
        query.is_.assert_called_once_with("opened_at", "null")   # a teacher press in between wins

    def test_a_schedule_ending_before_it_starts_does_not_stop_the_others(self):
        """2026-12-01: 20:34-13:34 was saved; its failed insert stopped every later course."""
        course = lambda code: dict(id=code, code=code, name=code, is_active=True)
        self.schedules = [dict(id="bad", course_id="X", day_of_week=1, start_time="08:00:00", end_time="07:00:00",
                               courses=course("X")),
                          dict(id="ok", course_id="Y", day_of_week=1, start_time="08:00:00", end_time="11:00:00",
                               courses=course("Y"))]
        self.tick(0, existing=[])
        (row, _), = self.written("insert")
        self.assertEqual(row["course_id"], "Y")

    TERM = {"id": "t1", "name": "1/2569", "start_date": "2026-09-01", "weeks": 16}

    def term_tick(self, term):
        """Courses: S1 in term t1, OTHER in another term, LOOSE1/LOOSE2 without a term."""
        course = lambda code, sem, term_id: dict(id=code, code=code, name=code, is_active=True,
                                                 semester=sem, term_id=term_id)
        self.schedules = [dict(id=c, course_id=c, day_of_week=1, start_time="08:00:00", end_time="11:00:00",
                               courses=course(c, sem, tid))
                          for c, sem, tid in (("S1", "1", "t1"), ("OTHER", "1", "t0"),
                                              ("LOOSE1", "1", None), ("LOOSE2", "2", None))]
        self.term = term
        self.tick(0, existing=[])
        return [row["course_id"] for row, _ in self.written("insert")]

    def test_only_the_current_terms_courses_get_a_class(self):
        """2026-12-02: a semester-2 course opened a class in term 1/2569."""
        self.assertEqual(self.term_tick(self.TERM), ["S1", "LOOSE1"])

    def test_no_classes_outside_the_term(self):
        ended = dict(self.TERM, start_date="2026-06-01", weeks=16)     # ended in September
        self.assertEqual(self.term_tick(ended), [])
        not_started = dict(self.TERM, start_date="2026-11-04")         # starts the day after
        self.assertEqual(self.term_tick(not_started), [])

    def test_no_term_set_filters_nothing(self):
        self.assertEqual(self.term_tick(None), ["S1", "OTHER", "LOOSE1", "LOOSE2"])

    def test_one_failed_insert_does_not_stop_the_others(self):
        course = lambda code: dict(id=code, code=code, name=code, is_active=True)
        self.schedules = [dict(id=c, course_id=c, day_of_week=1, start_time="08:00:00", end_time="11:00:00",
                               courses=course(c)) for c in ("X", "Y")]
        failed = []

        def insert_fails_once(row):
            if not failed:
                failed.append(row["course_id"])
                raise RuntimeError("23514 check constraint")
        self.insert_hook = insert_fails_once
        with patch.object(scheduler, "_log") as log:
            self.tick(0, existing=[])
        inserted = [row["course_id"] for row, _ in self.written("insert")]
        self.assertEqual(inserted, ["X", "Y"], "both tried; X failed, Y still created")
        self.assertEqual(failed, ["X"])
        log.error.assert_called()

    def test_a_teacher_opened_class_is_left_alone(self):
        self.tick(5, existing=[dict(id="s", is_open=True, end_time=None, opened_at=at(-3).isoformat())])
        self.assertEqual(self.written("update"), [])


class TeacherOpenRouteTests(unittest.TestCase):
    def setUp(self):
        self.web = Flask(__name__)
        self.web.config.update(SECRET_KEY="t", RATELIMIT_ENABLED=False, **CONFIG)
        app.limiter.init_app(self.web)
        self.web.register_blueprint(teacher.teacher_bp, url_prefix="/teacher")
        self.client = self.web.test_client()
        with self.client.session_transaction() as s:
            s.update(user_id="teacher-1", user_role="teacher", csrf_token="c")
        self.row = {"id": "s1", "start_time": START.isoformat(), "is_open": False, "end_time": None,
                    "courses": {"code": "T1", "name": "T", "teacher_id": "teacher-1"}}
        self.db = Mock()
        q = self.db.table.return_value
        for method in ["select", "eq", "maybe_single", "update", "is_"]:
            getattr(q, method).return_value = q
        q.execute.side_effect = lambda: SimpleNamespace(data=self.row if not q.update.called else [{"id": "s1"}])
        self.query = q
        for target, value in [("supabase_admin", self.db), ("log_audit_event", Mock())]:
            patcher = patch.object(teacher, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def press(self, minutes="10", now=at(-5)):
        with patch.object(teacher, "_now", return_value=now):
            return self.client.post("/teacher/session/s1/open", data={"csrf_token": "c", "minutes": minutes})

    def test_opens_with_the_chosen_minutes(self):
        response = self.press()
        self.assertEqual(response.status_code, 302)
        # Lands on the live head-count, not back on the dashboard.
        self.assertTrue(response.location.endswith("/teacher/session/s1"))
        changes = self.query.update.call_args.args[0]
        self.assertEqual(changes, {"is_open": True, "opened_at": at(-5).isoformat(),
                                   "opened_by": "teacher-1", "present_minutes": 10})
        self.query.is_.assert_called_once_with("end_time", "null")

    def test_refuses_too_early_bad_minutes_and_other_teachers(self):
        self.press(now=at(-30))
        self.press(minutes="0")
        self.row["courses"]["teacher_id"] = "someone-else"
        self.press()
        self.query.update.assert_not_called()

    def test_needs_the_csrf_token(self):
        response = self.client.post("/teacher/session/s1/open", data={"minutes": "5"})
        self.assertEqual(response.status_code, 403)

    def test_dashboard_marks_which_classes_can_be_opened_now(self):
        rows = {"courses": [{"id": "c"}], "beacons": [], "sessions": [
            dict(id="soon", start_time=at(10).isoformat(), is_open=False, end_time=None),
            dict(id="later", start_time=at(30).isoformat(), is_open=False, end_time=None),
            dict(id="open", start_time=at(0).isoformat(), is_open=True, end_time=None,
                 opened_at=at(0).isoformat(), present_minutes=7)]}
        db = Mock()

        def table(name):
            q = Mock()
            for method in ["select", "eq", "order", "in_", "limit", "gte", "lte"]:
                getattr(q, method).return_value = q
            q.execute.return_value = SimpleNamespace(data=rows[name])
            return q
        db.table.side_effect = table
        render = Mock(return_value="page")
        with patch.object(teacher, "supabase_admin", db), patch.object(teacher, "render_template", render), \
                patch.object(teacher, "datetime", wraps=datetime) as clock:
            clock.now.return_value = at(0)
            self.assertEqual(self.client.get("/teacher/dashboard").status_code, 200)
        today = {s["id"]: s for s in render.call_args.kwargs["today_sessions"]}
        self.assertEqual({k: v["can_open"] for k, v in today.items()}, {"soon": True, "later": False, "open": False})
        self.assertEqual(today["later"]["opens_from"], at(15).isoformat())
        self.assertEqual(today["open"]["on_time_until"], at(7).isoformat())

    def test_schedule_mode_has_no_button(self):
        self.web.config["SESSION_OPEN_MODE"] = "schedule"
        self.assertEqual(self.press().status_code, 404)


class TeacherCloseRouteTests(TeacherOpenRouteTests):
    """The teacher ends the class early (2026-12-01)."""

    def press_close(self, now=at(40), **form):
        with patch.object(teacher, "_now", return_value=now):
            return self.client.post("/teacher/session/s1/close", data={"csrf_token": "c", **form})

    def test_closes_now_and_goes_to_the_final_result(self):
        self.row["is_open"] = True
        response = self.press_close()
        self.assertTrue(response.location.endswith("/teacher/session/s1"))
        self.assertEqual(self.query.update.call_args.args[0], {"is_open": False, "end_time": at(40).isoformat()})
        self.query.eq.assert_any_call("is_open", True)   # only an open class is closed

    def test_another_teachers_class_is_not_closed(self):
        self.row["courses"]["teacher_id"] = "someone-else"
        self.press_close()
        self.query.update.assert_not_called()

    def test_close_needs_the_csrf_token(self):
        self.assertEqual(self.client.post("/teacher/session/s1/close").status_code, 403)


if __name__ == "__main__":
    unittest.main()
