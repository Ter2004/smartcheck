"""Admin deletes a user of any role (2026-12-09)."""
import unittest
from unittest.mock import MagicMock, patch

from flask import Flask

from app.routes import admin
from app.routes import auth as admin_auth


def fake_db(target, other_admins=(), courses=(), delete_error=None, auth_error=None):
    """A Supabase double: users lookup -> target; admin count; courses; delete; auth delete."""
    db = MagicMock()
    users, courses_tbl = MagicMock(), MagicMock()
    db.table.side_effect = lambda name: {"users": users, "courses": courses_tbl}.get(name, MagicMock())
    users.select.return_value.eq.return_value.maybe_single.return_value.execute.return_value.data = target
    users.select.return_value.eq.return_value.eq.return_value.neq.return_value.limit.return_value \
        .execute.return_value.data = list(other_admins)
    courses_tbl.select.return_value.eq.return_value.execute.return_value.data = list(courses)
    if delete_error:
        users.delete.return_value.eq.return_value.eq.return_value.execute.side_effect = delete_error
    if auth_error:
        db.auth.admin.delete_user.side_effect = auth_error
    return db, users


class UserDeleteTests(unittest.TestCase):
    def tearDown(self):
        admin_auth._REVOKED.clear()   # other test files log in as "u1" too

    def run_delete(self, db, user_id="u1", me="a1", confirm_name=None):
        web = Flask(__name__)
        web.secret_key = "test"
        data = {} if confirm_name is None else {"confirm_name": confirm_name}
        with web.test_request_context(f"/admin/users/{user_id}/delete", method="POST", data=data), \
                patch.object(admin, "supabase_admin", db), \
                patch.object(admin, "session", {"user_id": me}), \
                patch.object(admin, "url_for", return_value="/admin/users"), \
                patch.object(admin, "log_audit_event") as audit, \
                patch.object(admin, "flash") as flash:
            admin.user_delete.__wrapped__.__wrapped__.__wrapped__(user_id)
        return flash, audit

    def test_student_is_deleted_with_login_and_audited_after(self):
        db, users = fake_db({"role": "student", "full_name": "S", "student_id": "690101001"})
        flash, audit = self.run_delete(db)
        users.delete.return_value.eq.assert_called_once_with("id", "u1")
        db.auth.admin.delete_user.assert_called_once_with("u1")
        self.assertIn("u1", admin_auth._REVOKED, "an open login of the deleted user ends at once")
        admin_auth.unrevoke_sessions("u1")
        self.assertEqual(audit.call_args.kwargs["event_type"], "user_deleted")
        self.assertEqual(flash.call_args.args[1], "success")

    def test_failed_delete_writes_no_deleted_audit_and_keeps_login(self):
        db, _ = fake_db({"role": "student", "full_name": "S", "student_id": "1"}, delete_error=Exception("409"))
        flash, audit = self.run_delete(db)
        audit.assert_not_called()
        db.auth.admin.delete_user.assert_not_called()
        self.assertEqual(flash.call_args.args[1], "danger")

    def test_teacher_needs_the_typed_name(self):
        db, users = fake_db({"role": "teacher", "full_name": "อ.หนึ่ง ใจดี", "student_id": None})
        flash, _ = self.run_delete(db, confirm_name="อ.หนึ่ง")
        users.delete.assert_not_called()
        self.assertIn("ไม่ตรง", flash.call_args.args[0])

    def test_teacher_with_courses_is_refused(self):
        db, users = fake_db({"role": "teacher", "full_name": "T", "student_id": None},
                            courses=[{"code": "COC401", "section": 1}, {"code": "COC401", "section": 2}])
        flash, _ = self.run_delete(db, confirm_name="T")
        users.delete.assert_not_called()
        self.assertIn("COC401", flash.call_args.args[0])
        self.assertEqual(flash.call_args.args[0].count("COC401"), 1)

    def test_teacher_without_courses_is_deleted(self):
        db, users = fake_db({"role": "teacher", "full_name": "T", "student_id": None})
        flash, _ = self.run_delete(db, confirm_name=" T ")
        users.delete.assert_called_once()
        self.assertEqual(flash.call_args.args[1], "success")

    def test_last_admin_is_refused(self):
        db, users = fake_db({"role": "admin", "full_name": "A2", "student_id": None}, other_admins=[])
        flash, _ = self.run_delete(db, confirm_name="A2")
        users.delete.assert_not_called()
        self.assertIn("คนสุดท้าย", flash.call_args.args[0])

    def test_admin_with_another_active_admin_is_deleted(self):
        db, users = fake_db({"role": "admin", "full_name": "A2", "student_id": None}, other_admins=[{"id": "a1"}])
        flash, _ = self.run_delete(db, confirm_name="A2")
        users.delete.assert_called_once()

    def test_self_delete_is_refused(self):
        db, users = fake_db({"role": "admin", "full_name": "A1", "student_id": None})
        flash, _ = self.run_delete(db, user_id="a1", me="a1", confirm_name="A1")
        users.delete.assert_not_called()
        self.assertIn("ตัวเอง", flash.call_args.args[0])

    def test_login_removal_failure_still_reports_the_delete(self):
        db, _ = fake_db({"role": "student", "full_name": "S", "student_id": "1"}, auth_error=Exception("auth"))
        flash, audit = self.run_delete(db)
        self.assertEqual(audit.call_args.kwargs["event_type"], "user_deleted")
        self.assertEqual(flash.call_args.args[1], "warning")


if __name__ == "__main__":
    unittest.main()
