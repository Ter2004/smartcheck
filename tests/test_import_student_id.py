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
        self.render = render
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

    def test_given_id_already_used_creates_nothing(self):
        """2026-12-07: an ID in the system or twice in the file stops that row before any account."""
        db_users, errors = self.run_import(
            "full_name,role,student_id,faculty,major\n"
            "Sawasdee Wanjan,student,660105008,CoC,DE\n"
            "A,student,660105009,CoC,DE\n"
            "B,student,660105009,CoC,DE\n",
            taken={"660105008"})
        self.assertEqual([u["student_id"] for u in db_users], ["660105009"])
        self.assertEqual(len(errors), 2)
        self.assertIn("660105008 มีในระบบแล้ว", errors[0])
        self.assertIn("660105009 มีในระบบแล้ว", errors[1])

    def test_failed_users_row_removes_the_new_login(self):
        """2026-12-07: no Auth account is left behind when the users row is refused."""
        db = MagicMock()
        db.auth.admin.create_user.return_value = SimpleNamespace(user=SimpleNamespace(id="u-1"))
        db.table.return_value.insert.return_value.execute.side_effect = RuntimeError("duplicate key")
        with patch.object(admin, "supabase_admin", db), patch.object(admin, "initial_password", return_value="x"):
            with self.assertRaises(RuntimeError):
                admin.create_account("A", "student", "660105003", student_id="660105003")
        db.auth.admin.delete_user.assert_called_once_with("u-1")

    def test_no_major_and_no_id_creates_nothing(self):
        users, errors = self.run_import("full_name,email,role,student_id\nA,a@x,student,\n")
        self.assertEqual(users, [])
        self.assertIn("faculty และ major", errors[0])


    def test_no_email_column_uses_a_hidden_address_from_the_id(self):
        """Accounts are keyed by student ID / teacher code only (2026-12-02)."""
        users, errors = self.run_import(
            "full_name,role,student_id,faculty,major,entry_year,name_en\n"
            "A,student,,CoC,DE,2566,\n"
            "Dr B,teacher,,CoC,DE,,Somchai  Jaidee\n"
            "Dr C,teacher,,CoC,,,Sunee Jitdee\n")
        self.assertEqual(errors, [])
        self.assertEqual(users[0]["email"], "660105001@smartcheck.local")
        self.assertEqual([u["teacher_code"] for u in users[1:]], ["somchai.jaidee", "sunee.jitdee"])
        self.assertEqual(users[1]["email"], "somchai.jaidee@smartcheck.local")
        self.assertEqual([u["faculty_id"] for u in users[1:]], ["f-coc", "f-coc"])
        self.assertEqual(users[1]["name_en"], "Somchai Jaidee")
        self.assertIsNone(users[1]["student_id"])
        self.assertEqual(users[1]["major_id"], "m-de")
        self.assertNotIn("major_id", users[2])      # a teacher may have a faculty only

    def test_teacher_needs_faculty_and_english_name(self):
        users, errors = self.run_import(
            "full_name,role,faculty,major,name_en\n"
            "Dr B,teacher,,,Somchai Jaidee\n"
            "Dr C,teacher,CoC,DE,\n")
        self.assertEqual(users, [])
        self.assertIn("ต้องมี faculty", errors[0])
        self.assertIn("ภาษาอังกฤษ", errors[1])


    def test_same_names_are_noted_not_blocked(self):
        """2026-12-02: a name already there, or twice in the file, is a warning."""
        with patch.object(admin, "_same_names", return_value={"somchai jaidee": ["somchai.jaidee (อาจารย์)"]}):
            users, errors = self.run_import(
                "full_name,role,student_id,faculty,major,entry_year\n"
                "Somchai Jaidee,student,,CoC,DE,2566\n"
                "Ab Cd,student,,CoC,DE,2566\n"
                "AB  cd,student,,CoC,DE,2566\n")
        self.assertEqual((len(users), errors), (3, []))
        notes = [u["same_name"] for u in self.render.call_args.kwargs["created_users"]]
        self.assertEqual(notes, [["somchai.jaidee (อาจารย์)"], None, ["660105002 (นักศึกษา)"]])


if __name__ == "__main__":
    unittest.main()
