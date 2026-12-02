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
                              "detail": {"results": 3, "unfiltered": 0, "other_room": "6601B"}})
        self.assertEqual(row, {"session_id": SID, "source": "checkin", "result": "found", "ms": 412,
                               "detail": {"other_room": "6601B", "results": 3, "unfiltered": 0}})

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


if __name__ == "__main__":
    unittest.main()
