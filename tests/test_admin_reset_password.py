"""Admin resets a student's or teacher's password to a temporary one (Phase 15g, 2026-12-02)."""
import unittest
from unittest.mock import MagicMock, patch

from flask import Flask

from app.routes import admin


class ResetPasswordTests(unittest.TestCase):
    def run_reset(self, target, user_id="u1", me="a1", initial=None):
        db = MagicMock()
        db.table.return_value.select.return_value.eq.return_value.maybe_single.return_value \
            .execute.return_value.data = target
        web = Flask(__name__)
        web.secret_key = "test"
        web.config["INITIAL_PASSWORD"] = initial
        with web.test_request_context(f"/admin/users/{user_id}/reset-password", method="POST"), \
                patch.object(admin, "supabase_admin", db), \
                patch.object(admin, "session", {"user_id": me}), \
                patch.object(admin, "url_for", return_value="/admin/users"), \
                patch.object(admin, "render_template", return_value="page") as render, \
                patch.object(admin, "flash") as flash:
            result = admin.user_reset_password.__wrapped__.__wrapped__.__wrapped__(user_id)
        return result, render, flash, db

    def test_teacher_gets_a_temporary_password_shown_once(self):
        result, render, _, db = self.run_reset(
            {"role": "teacher", "full_name": "อ.สมชาย ใจดี", "student_id": None, "teacher_code": "05SJ"})
        self.assertEqual(result, "page")
        shown = render.call_args.kwargs["created_users"][0]
        self.assertEqual(shown["login"], "05SJ")
        self.assertTrue(render.call_args.kwargs["reset"])
        db.auth.admin.update_user_by_id.assert_called_once_with("u1", {"password": shown["temp_password"]})
        db.table.return_value.update.assert_called_once_with({"must_change_password": True})

    def test_testing_mode_resets_to_the_initial_password(self):
        _, render, _, db = self.run_reset(
            {"role": "student", "full_name": "S", "student_id": "660105001"}, initial="123456")
        self.assertEqual(render.call_args.kwargs["created_users"][0]["temp_password"], "123456")
        db.auth.admin.update_user_by_id.assert_called_once_with("u1", {"password": "123456"})

    def test_admin_accounts_and_self_are_refused(self):
        for target, me in (({"role": "admin", "full_name": "admin"}, "a1"),
                           ({"role": "teacher", "full_name": "T"}, "u1")):
            with self.subTest(role=target["role"], me=me):
                _, render, flash, db = self.run_reset(target, me=me)
                render.assert_not_called()
                db.auth.admin.update_user_by_id.assert_not_called()
                self.assertEqual(flash.call_args[0][1], "danger")

    def test_temporary_password_has_no_look_alike_characters(self):
        for _ in range(200):
            password = admin.temp_password()
            self.assertEqual(len(password), 10)
            self.assertFalse(set(password) & set("0o1liI"))


if __name__ == "__main__":
    unittest.main()
