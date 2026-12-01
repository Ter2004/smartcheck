"""CSV import gives students without an ID a new nine-digit one (Phase 10c, 2026-12-01)."""
import io
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flask import Flask

from app.routes import admin
from app.services import academic

COC = {"id": "f-coc", "code": "CoC", "number": 1, "majors": []}
DE = {"id": "m-de", "faculty_id": "f-coc", "code": "DE", "number": 5, "faculty": COC}
COC["majors"].append(DE)


class ImportIdTests(unittest.TestCase):
    def run_import(self, csv_text, taken=()):
        db = MagicMock()
        db.table.return_value.select.return_value.not_.is_.return_value.execute.return_value \
            .data = [{"student_id": t} for t in taken]
        db.auth.admin.create_user.side_effect = lambda body: SimpleNamespace(
            user=SimpleNamespace(id=body["email"]))
        inserted = []
        db.table.return_value.insert.side_effect = lambda row: inserted.append(row) or MagicMock()
        web = Flask(__name__)
        web.secret_key = "test"
        data = {"csv_file": (io.BytesIO(csv_text.encode("utf-8")), "s.csv")}
        with web.test_request_context("/admin/import-csv", method="POST", data=data,
                                      content_type="multipart/form-data"), \
                patch.object(admin, "supabase_admin", db), \
                patch.object(academic, "catalog", return_value=([COC], {"m-de": DE})), \
                patch.object(academic, "academic_year", return_value=2569), \
                patch.object(admin, "render_template", return_value="ok") as render, \
                patch.object(admin, "url_for", return_value="/x"), \
                patch.object(admin, "flash") as flash:
            admin.import_csv.__wrapped__.__wrapped__.__wrapped__()
        users = [r for r in inserted if "email" in r]
        errors = render.call_args.kwargs.get("error_rows") if render.called else \
            [c[0][0] for c in flash.call_args_list]
        return users, errors

    def test_rows_without_id_get_the_next_numbers(self):
        users, errors = self.run_import(
            "full_name,email,role,student_id,faculty,major,entry_year\n"
            "A,a@x,student,,CoC,DE,2566\n"
            "B,b@x,student,,CoC,DE,66\n"
            "C,c@x,student,,CoC,DE,\n",
            taken={"660105001"})
        self.assertEqual(errors, [])
        self.assertEqual([u["student_id"] for u in users], ["660105002", "660105003", "690105001"])
        self.assertNotIn("year_level", users[0])

    def test_given_id_is_kept(self):
        users, _ = self.run_import("full_name,email,role,student_id,faculty,major\nA,a@x,student,123,CoC,DE\n")
        self.assertEqual(users[0]["student_id"], "123")

    def test_no_major_and_no_id_creates_nothing(self):
        users, errors = self.run_import("full_name,email,role,student_id\nA,a@x,student,\n")
        self.assertEqual(users, [])
        self.assertIn("faculty และ major", errors[0])


if __name__ == "__main__":
    unittest.main()
