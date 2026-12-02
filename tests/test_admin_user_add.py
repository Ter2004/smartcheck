"""Admin adds one student or teacher (Phase 16, 2026-12-02)."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from flask import Flask

from app.routes import admin
from app.services import academic

COC = {"id": "f-coc", "code": "CoC", "number": 1, "majors": []}
DE = {"id": "m-de", "faculty_id": "f-coc", "code": "DE", "number": 5, "faculty": COC}


class UserAddTests(unittest.TestCase):
    def add(self, form, taken=()):
        db = MagicMock()
        db.table.return_value.select.return_value.not_.is_.return_value.execute.return_value.data = [
            {"student_id": t, "teacher_code": t} for t in taken]
        db.auth.admin.create_user.return_value = SimpleNamespace(user=SimpleNamespace(id="new"))
        inserted = []
        db.table.return_value.insert.side_effect = lambda row: inserted.append(row) or MagicMock()
        web = Flask(__name__)
        web.secret_key = "test"
        web.config["INITIAL_PASSWORD"] = "123456"
        with web.test_request_context("/admin/users/add", method="POST", data=form), \
                patch.object(admin, "supabase_admin", db), \
                patch.object(admin, "session", {"user_id": "a1"}), \
                patch.object(academic, "catalog", return_value=([COC], {"m-de": DE})), \
                patch.object(academic, "academic_year", return_value=2569), \
                patch.object(admin, "url_for", return_value="/admin/users"), \
                patch.object(admin, "render_template", return_value="page") as render, \
                patch.object(admin, "flash") as flash:
            admin.user_add.__wrapped__.__wrapped__.__wrapped__()
        users = [r for r in inserted if "role" in r]
        return users, render, flash, db

    def test_fourth_year_student_gets_an_id_from_2566(self):
        users, render, _, db = self.add(
            {"role": "student", "full_name": " Somchai  Jaidee ", "major_id": "m-de", "year_level": "4"},
            taken={"660105001"})
        self.assertEqual(users[0]["student_id"], "660105002")
        self.assertEqual(users[0]["full_name"], "Somchai Jaidee")
        self.assertEqual(users[0]["email"], "660105002@smartcheck.local")
        self.assertTrue(users[0]["must_change_password"])
        shown = render.call_args.kwargs["created_users"][0]
        self.assertEqual((shown["login"], shown["temp_password"]), ("660105002", "123456"))
        self.assertEqual(db.auth.admin.create_user.call_args[0][0]["password"], "123456")

    def test_first_year_student_starts_with_69(self):
        users, *_ = self.add({"role": "student", "full_name": "Ab Cd", "major_id": "m-de", "year_level": "1"})
        self.assertEqual(users[0]["student_id"], "690105001")

    def test_teacher_gets_a_code(self):
        users, render, *_ = self.add(
            {"role": "teacher", "full_name": "Dr. Somporn Sondee", "faculty_id": "f-coc"},
            taken={"somporn.sondee"})
        self.assertEqual(users[0]["teacher_code"], "somporn.sondee2")
        self.assertEqual(users[0]["faculty_id"], "f-coc")
        self.assertEqual(users[0]["name_en"], "Dr. Somporn Sondee")
        self.assertNotIn("student_id", users[0])
        self.assertNotIn("major_id", users[0])
        self.assertEqual(render.call_args.kwargs["created_users"][0]["login"], "somporn.sondee2")

    def test_teacher_major_must_be_in_the_faculty(self):
        users, *_ = self.add({"role": "teacher", "full_name": "Ab Cd", "faculty_id": "f-other",
                              "major_id": "m-de"})
        self.assertEqual(users, [])
        users, *_ = self.add({"role": "teacher", "full_name": "Ab Cd", "faculty_id": "f-coc",
                              "major_id": "m-de"})
        self.assertEqual((users[0]["teacher_code"], users[0]["major_id"]), ("ab.cd", "m-de"))

    def test_missing_fields_create_nothing(self):
        for form in ({"role": "student", "full_name": "", "major_id": "m-de", "year_level": "1"},
                     {"role": "student", "full_name": "A", "major_id": "", "year_level": "1"},
                     {"role": "student", "full_name": "A", "major_id": "m-de", "year_level": "9"},
                     {"role": "teacher", "full_name": "Somporn", "faculty_id": "f-coc"},
                     {"role": "teacher", "full_name": "Somporn Sondee", "major_id": "m-de"},
                     {"role": "student", "full_name": "สมชาย ใจดี", "major_id": "m-de", "year_level": "1"},
                     {"role": "admin", "full_name": "A", "major_id": "m-de"}):
            with self.subTest(form=form):
                users, render, flash, db = self.add(form)
                self.assertEqual(users, [])
                render.assert_not_called()
                db.auth.admin.create_user.assert_not_called()
                self.assertEqual(flash.call_args[0][1], "danger")


class SameNameTests(unittest.TestCase):
    """A full name already in the system: ask first, never block (2026-12-02)."""
    FORM = {"role": "teacher", "full_name": "thanin   THONGDEE", "faculty_id": "f-coc"}
    EXISTING = {"thanin thongdee": ["thanin.thongdee (อาจารย์)"]}

    def add(self, form):
        return UserAddTests.add(self, form, taken={"thanin.thongdee"})

    def test_asks_before_a_second_account(self):
        with patch.object(admin, "_same_names", return_value=self.EXISTING):
            users, render, _, db = self.add(self.FORM)
        self.assertEqual(users, [])
        db.auth.admin.create_user.assert_not_called()
        self.assertEqual(render.call_args[0][0], "admin/confirm_same_name.html")
        self.assertEqual(render.call_args.kwargs["same"], ["thanin.thongdee (อาจารย์)"])

    def test_confirmed_adds_with_a_note(self):
        with patch.object(admin, "_same_names", return_value=self.EXISTING):
            users, render, *_ = self.add({**self.FORM, "same_name_ok": "1"})
        self.assertEqual(users[0]["teacher_code"], "thanin.thongdee2")
        shown = render.call_args.kwargs["created_users"][0]
        self.assertEqual(shown["same_name"], ["thanin.thongdee (อาจารย์)"])

    def test_new_name_needs_no_question(self):
        with patch.object(admin, "_same_names", return_value={}):
            users, render, *_ = self.add({**self.FORM, "full_name": "Thitinan Thaisiam"})
        self.assertEqual(users[0]["teacher_code"], "thitinan.thaisiam")
        self.assertIsNone(render.call_args.kwargs["created_users"][0]["same_name"])


if __name__ == "__main__":
    unittest.main()
