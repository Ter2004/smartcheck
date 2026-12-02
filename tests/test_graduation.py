"""Students past year 4 graduate after the admin confirms (Phase 19f, 2026-12-02)."""
import unittest
from unittest.mock import MagicMock, patch

from flask import Flask

from app.routes import admin
from app.services import academic

STUDENTS = [
    {"id": "a", "full_name": "A", "student_id": "650105001", "major_id": None, "year_level": None},
    {"id": "b", "full_name": "B", "student_id": "660105001", "major_id": None, "year_level": None},
    {"id": "c", "full_name": "C", "student_id": "670105001", "major_id": None, "year_level": None},
    {"id": "d", "full_name": "D", "student_id": "001", "major_id": None, "year_level": 4},
]


def _db():
    db = MagicMock()
    db.table.return_value.select.return_value.eq.return_value.eq.return_value.order.return_value \
        .execute.return_value.data = [dict(s) for s in STUDENTS]
    return db


class GraduatesTests(unittest.TestCase):
    def test_past_year_four_by_id(self):
        with patch.object(admin, "supabase_admin", _db()), \
                patch.object(academic, "academic_year", return_value=2570):
            found = [g["id"] for g in admin._graduates()]
        # 2570: 65 -> year 6, 66 -> year 5, 67 -> year 4, old ID keeps its stored year
        self.assertEqual(found, ["a", "b"])

    def test_nobody_in_the_current_year(self):
        with patch.object(admin, "supabase_admin", _db()), \
                patch.object(academic, "academic_year", return_value=2569):
            self.assertEqual([g["id"] for g in admin._graduates()], ["a"])

    def test_only_ticked_graduates_are_closed(self):
        db = _db()
        web = Flask(__name__)
        web.secret_key = "test"
        # "c" (year 4) is sent too but is not past year 4: never closed
        with web.test_request_context("/", method="POST", data={"student_ids": ["b", "c"]}), \
                patch.object(admin, "supabase_admin", db), \
                patch.object(admin, "session", {"user_id": "admin1"}), \
                patch.object(academic, "academic_year", return_value=2570), \
                patch.object(admin, "log_audit_event") as log, \
                patch.object(admin, "url_for", return_value="/admin/term"), \
                patch.object(admin, "flash"):
            admin.term_graduate.__wrapped__.__wrapped__.__wrapped__()
        db.table.return_value.update.assert_called_once_with({"is_active": False})
        db.table.return_value.update.return_value.in_.assert_called_once_with("id", ["b"])
        self.assertEqual(log.call_args.kwargs["new_value"], "graduated")


if __name__ == "__main__":
    unittest.main()
