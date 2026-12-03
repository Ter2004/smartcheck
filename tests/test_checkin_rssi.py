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


if __name__ == "__main__":
    unittest.main()
