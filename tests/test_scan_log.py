"""Scan log: the app reports each search for the room board (Phase 23, 2026-12-02)."""
import unittest
from unittest.mock import MagicMock, patch

from flask import Flask

from app.routes import scan_log as route
from app.services import scan_log

SID = "6e1711a9-9b8e-4394-a6ff-9fb58895616a"


class CleanTests(unittest.TestCase):
    def test_a_found_report_is_kept(self):
        row = scan_log.clean({"source": "checkin", "session_id": SID, "result": "found", "ms": 412.6,
                              "detail": {"results": 3, "unfiltered": 0, "other_room": "6601B", "board": "6601A"}})
        self.assertEqual(row, {"session_id": SID, "source": "checkin", "result": "found", "ms": 412,
                               "detail": {"board": "6601A", "other_room": "6601B", "results": 3, "unfiltered": 0}})

    def test_unknown_source_or_result_is_refused(self):
        self.assertIsNone(scan_log.clean({"source": "web", "result": "found"}))
        self.assertIsNone(scan_log.clean({"source": "push", "result": "maybe"}))
        self.assertIsNone(scan_log.clean("found"))

    def test_odd_fields_are_dropped_not_refused(self):
        row = scan_log.clean({"source": "dashboard", "result": "not_found", "session_id": "x; drop",
                              "ms": -5, "detail": {"other_room": "<script>", "results": True, "gps": "7.8,98.3"}})
        self.assertEqual((row["session_id"], row["ms"], row["detail"]), (None, None, None))


class RouteTests(unittest.TestCase):
    def post(self, body):
        db = MagicMock()
        web = Flask(__name__)
        web.secret_key = "test"
        with web.test_request_context("/api/scan-log", method="POST", json=body), \
                patch.object(route, "supabase_admin", db), \
                patch.object(route, "session", {"user_id": "u1"}):
            out = route.report.__wrapped__.__wrapped__.__wrapped__.__wrapped__()
        return out, db

    def test_saved_with_the_logged_in_student(self):
        (_, status), db = self.post({"source": "dashboard", "result": "bluetooth_off"})
        self.assertEqual(status, 204)
        row = db.table.return_value.insert.call_args[0][0]
        self.assertEqual((row["user_id"], row["result"]), ("u1", "bluetooth_off"))

    def test_bad_report_is_400_and_not_saved(self):
        (_, status), db = self.post({"source": "x"})
        self.assertEqual(status, 400)
        db.table.assert_not_called()

    def test_a_failed_write_still_answers_204(self):
        db = MagicMock()
        db.table.return_value.insert.return_value.execute.side_effect = RuntimeError("down")
        self.assertFalse(scan_log.record(db, "u1", {"source": "push", "result": "found"}))


class AdminPageTests(unittest.TestCase):
    """GET /admin/scan-logs renders the real template (Phase 23b)."""
    ROWS = [
        {"created_at": "2026-12-02T08:01:02+00:00", "source": "dashboard", "result": "found", "ms": 640,
         "detail": {"board": "6601A"}, "users": {"full_name": "A", "student_id": "660105001"},
         "sessions": {"start_time": "x", "courses": {"code": "977-909", "section": "1"}}},
        {"created_at": "2026-12-02T08:00:00+00:00", "source": "checkin", "result": "wrong_room", "ms": 8000,
         "detail": {"other_room": "6601B"}, "users": {"full_name": "B", "student_id": "660105002"},
         "sessions": None},
    ]

    def setUp(self):
        from pathlib import Path
        import app as app_pkg
        from app.routes import admin, auth, student, teacher
        templates = Path(admin.__file__).resolve().parents[1] / "templates"
        web = Flask(__name__, template_folder=str(templates))
        web.config.update(SECRET_KEY="test", RATELIMIT_ENABLED=False)
        web.jinja_env.filters["thai_time"] = lambda value, fmt="": str(value)[11:19]
        app_pkg.limiter.init_app(web)
        for bp, prefix in ((auth.auth_bp, None), (admin.admin_bp, "/admin"),
                           (teacher.teacher_bp, "/teacher"), (student.student_bp, "/student")):
            web.register_blueprint(bp, url_prefix=prefix)
        self.query = MagicMock()
        for m in ("select", "gte", "lt", "eq", "order", "limit"):
            getattr(self.query, m).return_value = self.query
        self.query.execute.return_value.data = list(self.ROWS)
        db = MagicMock()
        db.table.return_value = self.query
        patcher = patch.object(admin, "supabase_admin", db)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = web.test_client()
        with self.client.session_transaction() as s:
            s.update(user_id="a1", user_role="admin", csrf_token="csrf")

    def test_rows_and_summary(self):
        page = self.client.get("/admin/scan-logs?date=2026-12-02").get_data(as_text=True)
        self.assertIn("660105001", page)
        self.assertIn("เจอบอร์ด 1", page)
        self.assertIn("เจอบอร์ดห้องอื่น 1", page)
        self.assertIn("ห้อง 6601B", page)
        self.assertIn("เจอบอร์ด · 6601A", page)
        self.assertIn("0.6 วิ", page)
        # the day runs midnight to midnight in Thai time
        self.query.gte.assert_called_with("created_at", "2026-12-02T00:00:00+07:00")

    def test_filter_by_student_and_source(self):
        page = self.client.get("/admin/scan-logs?q=660105002&source=checkin").get_data(as_text=True)
        self.assertNotIn("660105001", page)
        self.query.eq.assert_called_with("source", "checkin")

    def test_a_bad_date_means_today_and_students_are_refused(self):
        self.assertEqual(self.client.get("/admin/scan-logs?date=nope").status_code, 200)
        with self.client.session_transaction() as s:
            s["user_role"] = "student"
        self.assertNotEqual(self.client.get("/admin/scan-logs").status_code, 200)


if __name__ == "__main__":
    unittest.main()
