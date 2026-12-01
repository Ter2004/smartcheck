"""Course CSV import enrols existing students by student ID only (Phase 15e, 2026-12-02)."""
import io
import unittest
from unittest.mock import MagicMock, patch

from flask import Flask

from app.routes import admin


class CourseImportTests(unittest.TestCase):
    def run_import(self, csv_text, students=(), enrolled=()):
        db = MagicMock()
        users = db.table("users")
        enrolments = db.table("course_enrollments")
        db.table.side_effect = lambda name: users if name == "users" else enrolments
        users.select.return_value.eq.return_value.in_.return_value.execute.return_value.data = [
            {"id": f"u-{s}", "student_id": s} for s in students]
        enrolments.select.return_value.eq.return_value.execute.return_value.data = [
            {"student_id": f"u-{s}"} for s in enrolled]
        inserted = []
        enrolments.insert.side_effect = lambda row: inserted.append(row) or MagicMock()
        web = Flask(__name__)
        web.secret_key = "test"
        data = {"csv_file": (io.BytesIO(csv_text.encode("utf-8")), "c.csv")}
        with web.test_request_context("/admin/courses/c1/import-csv", method="POST", data=data,
                                      content_type="multipart/form-data"), \
                patch.object(admin, "supabase_admin", db), \
                patch.object(admin, "url_for", return_value="/x"), \
                patch.object(admin, "flash") as flash:
            admin.course_import_csv.__wrapped__.__wrapped__.__wrapped__("c1")
        messages = [c[0][0] for c in flash.call_args_list]
        return inserted, messages, db

    def test_enrols_by_student_id_and_skips_already_enrolled(self):
        inserted, messages, db = self.run_import(
            "student_id,full_name\n660105001,A\n660105002,B\n660105002,B again\n",
            students=["660105001", "660105002"], enrolled=["660105001"])
        self.assertEqual(inserted, [{"course_id": "c1", "student_id": "u-660105002"}])
        self.assertIn("เพิ่มนักศึกษาเข้ารายวิชา 1 คน", messages)
        self.assertIn("อยู่ในรายวิชาแล้ว 2 คน", messages)
        db.auth.admin.create_user.assert_not_called()

    def test_unknown_and_blank_ids_are_reported(self):
        inserted, messages, _ = self.run_import("student_id\n999999999\n\n,\n", students=[])
        self.assertEqual(inserted, [])
        self.assertTrue(any("ไม่พบนักศึกษารหัส 999999999" in m for m in messages))
        self.assertTrue(any("student_id ว่าง" in m for m in messages))

    def test_file_without_student_id_column(self):
        inserted, messages, _ = self.run_import("email,full_name\na@x,A\n")
        self.assertEqual(inserted, [])
        self.assertEqual(messages, ["ไฟล์ต้องมีคอลัมน์ student_id"])


if __name__ == "__main__":
    unittest.main()
