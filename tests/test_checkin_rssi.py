"""Phase 26a (2026-12-03): the RSSI a check-in heard is cleaned, stored and shown; it decides nothing."""
import unittest
from unittest.mock import MagicMock, patch

from flask import Flask, g

from app.routes import api_checkin, teacher


def report(boards, window_ms=3000):
    return {"ble_rssi": {"window_ms": window_ms, "boards": boards}}


class ClientRssiTests(unittest.TestCase):
    def test_strongest_board_median_and_clean_detail(self):
        strongest, detail = api_checkin._client_rssi(report({
            "6601A": {"n": 28, "median": -62.5, "max": -55},
            "6601B": {"n": 20, "median": -70, "max": -64}}))
        self.assertEqual(strongest, -62)
        self.assertEqual(detail, {"window_ms": 3000, "boards": {
            "6601A": {"n": 28, "median": -62.5, "max": -55},
            "6601B": {"n": 20, "median": -70.0, "max": -64}}})

    def test_bad_boards_are_dropped_not_trusted(self):
        strongest, detail = api_checkin._client_rssi(report({
            "6601A": {"n": 5, "median": -64, "max": -60},
            "<b>x</b>": {"n": 5, "median": -40, "max": -40},     # not a board code
            "6601B": {"n": 5, "median": 5, "max": 5},            # positive dBm
            "6601C": {"n": 0, "median": -50, "max": -50},        # no samples
            "6601D": {"n": True, "median": -50, "max": -50},     # bool is not a count
            "6601E": {"n": 5, "median": "-30", "max": -30}}))    # text
        self.assertEqual(strongest, -64)
        self.assertEqual(list(detail["boards"]), ["6601A"])

    def test_missing_or_odd_reports_store_nothing(self):
        for data in ({}, {"ble_rssi": None}, {"ble_rssi": "x"}, {"ble_rssi": {"boards": []}},
                     report({}), report({"6601A": {"n": 3}})):
            self.assertEqual(api_checkin._client_rssi(data), (None, None))

    def test_odd_window_is_kept_as_unknown(self):
        _, detail = api_checkin._client_rssi(report({"6601A": {"n": 1, "median": -60, "max": -60}}, window_ms=-5))
        self.assertIsNone(detail["window_ms"])


class InsertTests(unittest.TestCase):
    """_record_attendance stores the RSSI, and still records when the columns are missing."""

    def run_insert(self, rssi, insert_errors=()):
        web = Flask(__name__)
        rows, errors = [], list(insert_errors)
        table = MagicMock()

        def insert(row):
            rows.append(dict(row))
            q = MagicMock()
            if errors:
                q.execute.side_effect = errors.pop(0)
            return q
        table.insert.side_effect = insert
        dup = MagicMock(data=[])
        with web.test_request_context("/"), \
                patch.object(api_checkin, "supabase_admin") as db, \
                patch.object(api_checkin.class_open, "checkin_status", return_value="present"):
            db.table.return_value = table
            g.checkin_board = "6601A"
            g.checkin_rssi, g.checkin_rssi_detail = rssi
            future = MagicMock()
            future.result.return_value = dup
            api_checkin._record_attendance({}, "s1", "u1", 0.9, True, "passive", None,
                                           {"validate": 0, "session": 0, "temporal": 0, "fasnet": 0,
                                            "onnx": 0, "embed": 0, "verify": 0}, 0.0, 0.0,
                                           duplicate_read=future)
        return rows

    def test_rssi_goes_into_the_attendance_row(self):
        rows = self.run_insert((-62, {"window_ms": 3000, "boards": {}}))
        self.assertEqual(rows[0]["ble_rssi"], -62)
        self.assertEqual(rows[0]["board_code"], "6601A")

    def test_missing_columns_retry_without_rssi(self):
        err = Exception("Could not find the 'ble_rssi' column of 'attendance' in the schema cache")
        rows = self.run_insert((-62, {"window_ms": 3000, "boards": {}}), insert_errors=[err])
        self.assertEqual(len(rows), 2)
        self.assertNotIn("ble_rssi", rows[1])

    def test_no_rssi_no_extra_columns(self):
        rows = self.run_insert((None, None))
        self.assertNotIn("ble_rssi", rows[0])


class BoardLabelTests(unittest.TestCase):
    def test_label(self):
        self.assertEqual(teacher.board_label({"board_code": "6601A", "ble_rssi": -62}), "6601A · -62")
        self.assertEqual(teacher.board_label({"board_code": "6601A", "ble_rssi": None}), "6601A")
        self.assertEqual(teacher.board_label({"board_code": "6601A"}), "6601A")
        self.assertIsNone(teacher.board_label({"board_code": None, "ble_rssi": -60}))


class RssiGateTests(unittest.TestCase):
    """Phase 27b/28a: a room with rssi_min judges board check-ins in three states."""

    def setUp(self):
        self.web = Flask(__name__)

    def gate(self, rssi, cut=-66, board="6601A", n=10):
        sess = {"id": "s1", "beacons": {"room_name": "6601", "rssi_min": cut}}
        detail = None if rssi is None else {"window_ms": 5000, "boards": {"6601A": {"n": n, "median": rssi, "max": rssi}}}
        with self.web.test_request_context("/"):
            g.checkin_board, g.checkin_rssi, g.checkin_rssi_detail = board, rssi, detail
            result = api_checkin._rssi_gate(sess)
            if result is None:
                return None
            response, status = result
            return status, response.get_json()

    def test_strong_enough_passes(self):
        self.assertIsNone(self.gate(-66))
        self.assertIsNone(self.gate(-50))

    def test_just_under_the_cut_is_uncertain_with_a_retry(self):
        for rssi in (-67, -72):          # cut -66, band 6 dB: -67..-72 uncertain
            status, body = self.gate(rssi)
            self.assertEqual(status, 400)
            self.assertEqual(body["error_code"], "rssi_weak")
            self.assertEqual(body["rssi_state"], "uncertain")
            self.assertTrue(body["retry_rssi"])
            self.assertTrue(body["retry_room_code"])

    def test_well_under_the_cut_is_outside_without_a_relisten(self):
        for rssi in (-73, -90):
            status, body = self.gate(rssi)
            self.assertEqual(status, 400)
            self.assertEqual(body["error_code"], "rssi_outside")
            self.assertEqual(body["rssi_state"], "outside")
            self.assertNotIn("retry_rssi", body)
            self.assertTrue(body["retry_room_code"])

    def test_too_few_adverts_is_uncertain_even_when_strong(self):
        status, body = self.gate(-55, n=api_checkin.RSSI_MIN_SAMPLES - 1)
        self.assertEqual((status, body["error_code"], body["rssi_state"]), (400, "rssi_weak", "few"))
        self.assertTrue(body["retry_rssi"])
        self.assertIsNone(self.gate(-55, n=api_checkin.RSSI_MIN_SAMPLES))

    def test_samples_of_all_boards_count_together(self):
        sess = {"id": "s1", "beacons": {"room_name": "6601", "rssi_min": -66}}
        detail = {"window_ms": 5000, "boards": {"6601A": {"n": 2, "median": -60, "max": -58},
                                                "6601B": {"n": 2, "median": -64, "max": -62}}}
        with self.web.test_request_context("/"):
            g.checkin_board, g.checkin_rssi, g.checkin_rssi_detail = "6601A", -60, detail
            self.assertIsNone(api_checkin._rssi_gate(sess))

    def test_no_report_is_uncertain_never_accepted(self):
        status, body = self.gate(None)
        self.assertEqual((body["error_code"], body["rssi_state"]), ("rssi_weak", "uncertain"))

    def test_room_without_cut_and_non_board_checkins_are_not_gated(self):
        self.assertIsNone(self.gate(-95, cut=None))
        self.assertIsNone(self.gate(None, board=None))     # teacher code / LINE: no board

    def test_no_lock_out_after_many_failed_tries(self):
        # 12-03: the three-try lock-out was removed; a strong reading always passes.
        for _ in range(6):
            status, body = self.gate(-80)
            self.assertEqual((status, body["error_code"]), (400, "rssi_outside"))
        self.assertIsNone(self.gate(-60))
        self.assertFalse(hasattr(api_checkin, "_rssi_rejects"))

    def test_session_query_reads_the_cut(self):
        import inspect
        self.assertIn("rssi_min", inspect.getsource(api_checkin._eligible))


class RoomRssiAdminTests(unittest.TestCase):
    def test_clean_rssi_min(self):
        from app.routes import admin
        self.assertIsNone(admin.clean_rssi_min(""))
        self.assertIsNone(admin.clean_rssi_min("  "))
        self.assertEqual(admin.clean_rssi_min("-66"), -66)
        self.assertEqual(admin.clean_rssi_min("−70"), -70)             # Unicode minus from a phone keyboard
        for bad in ("abc", "-66.5", "-101", "-39", "10"):
            with self.assertRaises(ValueError):
                admin.clean_rssi_min(bad)

    def test_room_card_shows_the_cut(self):
        from app.routes import admin
        rooms = admin.board_rooms([
            {"room_name": "6601", "ble_room_code": "6601A", "rssi_min": -66},
            {"room_name": "6601", "ble_room_code": "6601B", "rssi_min": -66},
            {"room_name": "6602", "ble_room_code": "6602A", "rssi_min": None}])
        self.assertEqual([r["rssi_min"] for r in rooms], [-66, None])


if __name__ == "__main__":
    unittest.main()
