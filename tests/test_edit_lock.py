"""A finished term's attendance locks 14 days after its last class day (Phase 22c, 2026-12-02)."""
import unittest
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flask import Flask

from app.routes import teacher
from app.services import academic

T1 = {"id": "t1", "name": "1/2569", "start_date": "2026-09-01", "weeks": 16}   # last class 2026-12-21


class DeadlineTests(unittest.TestCase):
    def test_deadline_is_last_class_day_plus_14(self):
        self.assertEqual(academic.edit_deadline(date(2026, 10, 5), [T1]), date(2027, 1, 4))
        self.assertEqual(academic.edit_deadline(date(2026, 12, 21), [T1]), date(2027, 1, 4))

    def test_outside_every_term_nothing_locks(self):
        self.assertIsNone(academic.edit_deadline(date(2026, 12, 22), [T1]))
        self.assertIsNone(academic.edit_deadline(date(2026, 10, 5), []))


class LockTests(unittest.TestCase):
    def lock(self, today):
        db = MagicMock()
        db.table.return_value.select.return_value.execute.return_value = SimpleNamespace(data=[T1])
        real = teacher.datetime

        class Fixed(real):
            @classmethod
            def now(cls, tz=None):
                return real(today.year, today.month, today.day, 12, tzinfo=tz)
        with patch.object(teacher, "supabase_admin", db), patch.object(teacher, "datetime", Fixed):
            return teacher._edit_lock("2026-10-05T02:00:00+00:00")

    def test_open_until_the_deadline_then_locked(self):
        self.assertEqual(self.lock(date(2027, 1, 4)), (False, date(2027, 1, 4)))
        self.assertEqual(self.lock(date(2027, 1, 5)), (True, date(2027, 1, 4)))

    def test_locked_override_changes_nothing(self):
        db = MagicMock()
        db.table.return_value.select.return_value.eq.return_value.maybe_single.return_value \
            .execute.return_value = SimpleNamespace(data={
                "course_id": "c1", "start_time": "2026-10-05T02:00:00+00:00",
                "courses": {"teacher_id": "teacher-1"}})
        web = Flask(__name__)
        web.secret_key = "test"
        with web.test_request_context("/", method="POST", data={"student_id": "s1", "status": "present"}), \
                patch.object(teacher, "supabase_admin", db), \
                patch.object(teacher, "session", {"user_id": "teacher-1"}), \
                patch.object(teacher, "_edit_lock", return_value=(True, date(2027, 1, 4))), \
                patch.object(teacher, "url_for", return_value="/back"), \
                patch.object(teacher, "flash") as flash:
            fn = teacher.override_attendance
            while hasattr(fn, "__wrapped__"):
                fn = fn.__wrapped__
            fn("sess-1")
        self.assertEqual(flash.call_args[0], (teacher.LOCKED_MSG, "warning"))
        db.table.return_value.insert.assert_not_called()
        db.table.return_value.update.assert_not_called()


if __name__ == "__main__":
    unittest.main()
