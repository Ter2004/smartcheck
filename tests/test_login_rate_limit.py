"""Login limits: a classroom behind one address can sign in; one account cannot be guessed fast."""
import unittest
from unittest.mock import patch

import app as app_pkg
from app import create_app


class LoginRateLimitTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.config.update(TESTING=False, RATELIMIT_ENABLED=True)
        # Other tests init the shared limiter on apps with RATELIMIT_ENABLED=False.
        limiter = app_pkg.limiter
        self.addCleanup(setattr, limiter, "enabled", limiter.enabled)
        limiter.init_app(self.app)
        limiter.enabled = True
        limiter.reset()
        self.client = self.app.test_client()
        from app.routes import auth
        self.sign_in = patch.object(auth, "supabase")
        self.mock = self.sign_in.start().auth.sign_in_with_password
        self.mock.side_effect = Exception("Invalid login credentials")
        self.addCleanup(self.sign_in.stop)
        self.addCleanup(app_pkg.limiter.reset)

    def _csrf(self):
        self.client.get("/login", environ_base={"REMOTE_ADDR": "10.1.1.1"})
        with self.client.session_transaction() as s:
            return s.get("csrf_token", "")

    def post(self, email, ip="10.1.1.1"):
        return self.client.post("/login", data={"email": email, "password": "wrong", "csrf_token": self._csrf()},
                                environ_base={"REMOTE_ADDR": ip})

    def test_one_account_is_limited_to_10_attempts_a_minute(self):
        for _ in range(13):
            self.post("someone@example.com")
        self.assertEqual(self.mock.call_count, 10)

    def test_short_test_ids_share_the_account_key(self):
        for _ in range(6):
            self.post("STD1")
        for _ in range(6):
            self.post("std1@smartcheck.local")
        self.assertEqual(self.mock.call_count, 10)

    def test_forty_students_behind_one_address_all_reach_sign_in(self):
        for i in range(40):
            self.post(f"student{i}@example.com")
        self.assertEqual(self.mock.call_count, 40)

    def test_one_address_is_capped_at_100_attempts_a_minute(self):
        for i in range(105):
            self.post(f"student{i}@example.com")
        self.assertEqual(self.mock.call_count, 100)

    def test_sign_in_page_opens_more_than_200_times_an_hour_from_one_address(self):
        codes = {self.client.get("/login", environ_base={"REMOTE_ADDR": "10.2.2.2"}).status_code
                 for _ in range(250)}
        self.assertEqual(codes, {200})


if __name__ == "__main__":
    unittest.main()
