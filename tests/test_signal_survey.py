"""One-off signal survey of room 6601: tap a seat, the phone reports the boards it heard (2026-12-02)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from flask import Flask

from app.services import signal_survey as survey


class CleanTests(unittest.TestCase):
    def test_status_from_the_room_boards_only(self):
        row = survey.clean({"point": "7", "boards": [{"code": "6601A", "n": 40, "first_ms": 400, "best": -70, "avg": -78}]})
        self.assertEqual(row["status"], "ok")
        self.assertEqual(survey.clean({"point": "7", "boards": [{"code": "6601B", "n": 2, "first_ms": 5200}]})["status"], "slow")
        # only the next room's board: not found
        self.assertEqual(survey.clean({"point": "7", "boards": [{"code": "6602A", "n": 9, "first_ms": 100}]})["status"], "no")
        self.assertEqual(survey.clean({"point": "O1", "boards": []})["status"], "no")
        self.assertEqual(survey.clean({"point": "O1", "error": "bluetooth_off"})["status"], "error")

    def test_bad_reports_are_refused_and_odd_boards_dropped(self):
        self.assertIsNone(survey.clean({"point": "99"}))
        self.assertIsNone(survey.clean({"point": "1", "error": "boom"}))
        self.assertIsNone(survey.clean("x"))
        row = survey.clean({"point": "1", "boards": [{"code": "<b>"}, {"code": "6601A", "n": True, "best": 50}]})
        self.assertEqual(row["boards"], [{"code": "6601A", "n": 0, "first_ms": None, "best": 20, "avg": None}])

    def test_file_keeps_every_try_and_a_new_round_archives_it(self):
        with tempfile.TemporaryDirectory() as d:
            survey.append(d, survey.clean({"point": "1", "boards": []}))
            survey.append(d, survey.clean({"point": "1", "boards": [{"code": "6601A", "n": 3, "first_ms": 900}]}))
            latest = survey.latest(d)
            self.assertEqual((latest["1"]["status"], latest["1"]["tries"]), ("ok", 2))
            name = survey.archive(d)
            self.assertTrue(name.startswith("signal_survey-"))
            self.assertEqual(survey.latest(d), {})
            self.assertEqual(len((Path(d) / name).read_text(encoding="utf-8").splitlines()), 2)
            self.assertIsNone(survey.archive(d))


class PageTests(unittest.TestCase):
    def setUp(self):
        import app as app_pkg
        from app.routes import admin, auth, student, teacher
        templates = Path(admin.__file__).resolve().parents[1] / "templates"
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        web = Flask(__name__, template_folder=str(templates), instance_path=self.dir.name)
        web.config.update(SECRET_KEY="test", RATELIMIT_ENABLED=False)
        web.jinja_env.filters["thai_time"] = lambda value, fmt="": str(value)
        app_pkg.limiter.init_app(web)
        for bp, prefix in ((auth.auth_bp, None), (admin.admin_bp, "/admin"),
                           (teacher.teacher_bp, "/teacher"), (student.student_bp, "/student")):
            web.register_blueprint(bp, url_prefix=prefix)
        patcher = patch.object(admin, "supabase_admin", MagicMock())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = web.test_client()

    def login(self, role):
        with self.client.session_transaction() as s:
            s.update(user_id="a1", user_role=role, csrf_token="csrf")

    def test_admin_scans_a_point_and_the_page_shows_it(self):
        self.login("admin")
        res = self.client.post("/admin/signal-survey/result", headers={"X-CSRF-Token": "csrf"},
                               json={"point": "12", "boards": [{"code": "6601B", "n": 30, "first_ms": 300, "best": -81}]})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["status"], "ok")
        page = self.client.get("/admin/signal-survey").get_data(as_text=True)
        self.assertIn("ทดสอบสัญญาณห้อง 6601", page)
        self.assertIn('"6601B"', page)
        line = (Path(self.dir.name) / survey.FILE).read_text(encoding="utf-8")
        self.assertEqual(json.loads(line)["point"], "12")

    def test_bad_report_400_and_no_csrf_refused(self):
        self.login("admin")
        self.assertEqual(self.client.post("/admin/signal-survey/result", headers={"X-CSRF-Token": "csrf"},
                                          json={"point": "nope"}).status_code, 400)
        self.assertNotEqual(self.client.post("/admin/signal-survey/result", json={"point": "1"}).status_code, 200)

    def test_one_wrong_point_is_deleted_alone(self):
        self.login("admin")
        h = {"X-CSRF-Token": "csrf"}
        for point in ("3", "4"):
            self.client.post("/admin/signal-survey/result", headers=h, json={"point": point, "boards": []})
        self.assertEqual(self.client.post("/admin/signal-survey/delete", headers=h, json={"point": "4"}).status_code, 200)
        self.assertEqual(self.client.post("/admin/signal-survey/delete", headers=h, json={"point": "zz"}).status_code, 400)
        latest = survey.latest(self.dir.name)
        self.assertEqual(sorted(latest), ["3"])
        # scanned again after the delete: back on the plan, earlier tries still counted
        self.client.post("/admin/signal-survey/result", headers=h, json={"point": "4", "boards": []})
        self.assertEqual(survey.latest(self.dir.name)["4"]["tries"], 2)

    def test_students_cannot_open_it(self):
        self.login("student")
        self.assertNotEqual(self.client.get("/admin/signal-survey").status_code, 200)


if __name__ == "__main__":
    unittest.main()
