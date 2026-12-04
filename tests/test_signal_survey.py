"""One-off signal survey of room 6601: tap a seat, the phone reports the boards it heard (2026-12-02)."""
import csv
import io
import json
import re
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


class CalibrationV2Tests(unittest.TestCase):
    """Phase 25 (2026-12-03): samples, round settings, corridor points, CSV."""

    def report(self, **extra):
        return {"point": "BL", "scan_ms": 30000, "tx_dbm": 3, "door": "closed", "occupancy": "empty",
                "purpose": "calibrate", "antenna": "A back 1.98 m", "phone": "Redmi 24094RAD4G",
                "boards": [{"code": "6601A", "n": 5, "first_ms": 999, "best": -1, "avg": -1, "codes": 2,
                            "samples": [[400, -70], [120, -66], [900, -74], [1500, -68], [2000, -72]]}],
                **extra}

    def test_server_computes_the_stats_from_the_samples(self):
        b = survey.clean(self.report())["boards"][0]
        self.assertEqual(b["stats"], {"n": 5, "median": -70, "min": -74, "max": -66, "mean": -70.0, "sd": 2.83})
        # the phone's own best/avg/first_ms are replaced by the samples' values
        self.assertEqual((b["best"], b["avg"], b["first_ms"], b["codes"]), (-66, -70, 120, 2))
        self.assertEqual(b["samples"][0], [120, -66])   # time order

    def test_round_settings_are_kept_and_bad_ones_dropped(self):
        row = survey.clean(self.report())
        self.assertEqual((row["tx_dbm"], row["door"], row["occupancy"], row["purpose"], row["inside"]),
                         (3, "closed", "empty", "calibrate", True))
        self.assertEqual(row["phone"], "Redmi 24094RAD4G")
        odd = survey.clean(self.report(tx_dbm=4, door="ajar", purpose=True, phone="<script>x</script>"))
        self.assertEqual((odd["tx_dbm"], odd["door"], odd["purpose"]), (None, None, None))
        self.assertNotIn("<", odd["phone"])
        self.assertEqual(survey.clean(self.report(tx_dbm=0))["tx_dbm"], 0)
        self.assertIsNone(survey.clean(self.report(tx_dbm=True))["tx_dbm"])

    def test_bad_samples_are_dropped(self):
        rep = self.report()
        rep["boards"][0]["samples"] = [[1, -60], ["x", -61], [2, 5], [3], [999999, -62], [4, float("nan")], [5, True]]
        b = survey.clean(rep)["boards"][0]
        self.assertEqual(b["samples"], [[1, -60]])

    def test_corridor_points_are_outside_and_seats_inside(self):
        self.assertFalse(survey.clean({"point": "C10", "boards": []})["inside"])
        self.assertTrue(survey.clean({"point": "24", "boards": []})["inside"])
        self.assertTrue(set(survey.KEY_POINTS) <= survey.POINT_IDS)

    def test_latest_leaves_the_samples_in_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            survey.append(d, survey.clean(self.report()))
            self.assertNotIn("samples", survey.latest(d)["BL"]["boards"][0])
            self.assertIn("samples", (Path(d) / survey.FILE).read_text(encoding="utf-8"))

    def test_csv_summary_and_samples_skip_deleted_tries(self):
        with tempfile.TemporaryDirectory() as d:
            survey.append(d, survey.clean(self.report()))
            survey.append(d, survey.clean({"point": "O1", "boards": []}))            # a wrong tap...
            survey.append(d, survey.deleted("O1"))                                  # ...taken off
            survey.append(d, {"at": "x", "point": "3", "status": "ok", "boards": [  # a v1 row, no samples
                {"code": "6601B", "n": 7, "first_ms": 50, "best": -88, "avg": -91}]})
            rows = list(csv.DictReader(io.StringIO(survey.export_csv(d, [survey.FILE]))))
            self.assertEqual([r["point"] for r in rows], ["BL", "3"])
            self.assertEqual((rows[0]["median"], rows[0]["sd"], rows[0]["tx_dbm"], rows[0]["inside"]),
                             ("-70", "2.83", "3", "1"))
            self.assertEqual((rows[1]["median"], rows[1]["max"], rows[1]["mean"], rows[1]["has_samples"]),
                             ("", "-88", "-91", "0"))
            samples = list(csv.DictReader(io.StringIO(survey.export_csv(d, [survey.FILE], samples=True))))
            self.assertEqual(len(samples), 5)
            self.assertEqual((samples[0]["board"], samples[0]["rssi"]), ("6601A", "-66"))

    def test_no_board_heard_is_one_csv_row(self):
        with tempfile.TemporaryDirectory() as d:
            survey.append(d, survey.clean({"point": "C6", "boards": []}))
            rows = list(csv.DictReader(io.StringIO(survey.export_csv(d, [survey.FILE]))))
            self.assertEqual((len(rows), rows[0]["board"], rows[0]["n"], rows[0]["status"]), (1, "", "0", "no"))

    def test_rounds_lists_survey_files_only(self):
        with tempfile.TemporaryDirectory() as d:
            for name in (survey.FILE, "signal_survey-20261202-190405.jsonl",
                         "signal_survey-round1-before-antenna-20261202.jsonl", "other.jsonl", "signal_survey.txt"):
                (Path(d) / name).write_text("", encoding="utf-8")
            self.assertEqual(survey.rounds(d), [survey.FILE, "signal_survey-round1-before-antenna-20261202.jsonl",
                                                "signal_survey-20261202-190405.jsonl"])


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
        self.assertNotEqual(self.client.get("/admin/signal-survey/export.csv").status_code, 200)

    def test_csv_export_of_a_round_and_unknown_names_refused(self):
        self.login("admin")
        h = {"X-CSRF-Token": "csrf"}
        self.client.post("/admin/signal-survey/result", headers=h, json={
            "point": "C3", "tx_dbm": 0, "boards": [{"code": "6601B", "samples": [[10, -80], [20, -82]]}]})
        res = self.client.get("/admin/signal-survey/export.csv")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/csv", res.headers["Content-Type"])
        text = res.get_data(as_text=True).lstrip("﻿")
        rows = list(csv.DictReader(io.StringIO(text)))
        self.assertEqual((rows[0]["point"], rows[0]["median"], rows[0]["tx_dbm"]), ("C3", "-81.0", "0"))
        self.assertEqual(self.client.get("/admin/signal-survey/export.csv?round=all&samples=1").status_code, 200)
        for bad in ("../secret.jsonl", "signal_survey-x.jsonl", "nope"):
            self.assertEqual(self.client.get("/admin/signal-survey/export.csv", query_string={"round": bad}).status_code, 404)
        page = self.client.get("/admin/signal-survey").get_data(as_text=True)
        self.assertIn("C10", page)
        self.assertIn("set-tx", page)

    def test_admin_moves_a_board_and_scans_record_where_it_was(self):
        # Phase 30 (2026-12-04)
        self.login("admin")
        h = {"X-CSRF-Token": "csrf"}
        res = self.client.post("/admin/signal-survey/board", headers=h, json={"id": "A", "x": 300, "y": 900})
        self.assertEqual(res.status_code, 200)
        self.assertEqual([(b["id"], b["x"], b["y"]) for b in res.get_json()["boards"]],
                         [("A", 300, 900), ("B", 1118, 300)])
        for bad in ({"id": "C", "x": 1, "y": 1}, {"id": "A", "x": -1, "y": 1},
                    {"id": "A", "x": 1, "y": survey.IMAGE_H + 1}, {"id": "A", "x": "1", "y": 1}):
            self.assertEqual(self.client.post("/admin/signal-survey/board", headers=h, json=bad).status_code, 400)
        self.assertNotEqual(self.client.post("/admin/signal-survey/board", json={"id": "A", "x": 1, "y": 1}).status_code, 200)
        self.client.post("/admin/signal-survey/result", headers=h, json={"point": "3", "boards": []})
        line = (Path(self.dir.name) / survey.FILE).read_text(encoding="utf-8")
        self.assertEqual(json.loads(line)["board_xy"], {"A": [300, 900], "B": [1118, 300]})
        page = self.client.get("/admin/signal-survey").get_data(as_text=True)
        self.assertIn('"x": 300', page)
        self.assertIn("board-move", page)
        # the first test position stays on the page for "back to the first place"
        first = re.search(r"FIRST_BOARDS = (\[.*?\]);", page).group(1)
        self.assertEqual([(b["id"], b["x"], b["y"]) for b in json.loads(first)], [("A", 650, 1040), ("B", 1118, 300)])
        self.assertIn("บอร์ดกลับจุดที่ทดลองครั้งแรก", page)

    def test_board_positions_default_and_bad_file(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(survey.board_positions(d), survey.BOARDS)
            (Path(d) / survey.BOARD_FILE).write_text('{"A": [99999, 1], "B": "x"}', encoding="utf-8")
            self.assertEqual(survey.board_positions(d), survey.BOARDS)
            (Path(d) / survey.BOARD_FILE).write_text("not json", encoding="utf-8")
            self.assertEqual(survey.board_positions(d), survey.BOARDS)


if __name__ == "__main__":
    unittest.main()
