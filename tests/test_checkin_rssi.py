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
    """Phase 27b/28a/29: a room's measured boards judge board check-ins in three states."""

    def setUp(self):
        self.web = Flask(__name__)

    def run_gate(self, boards, cuts, board="6601A"):
        sess = {"id": "s1", "beacons": {"room_name": "6601", "ble_room_code": "6601A", "rssi_min": -66}}
        detail = None if boards is None else {"window_ms": 5000, "boards": boards}
        with self.web.test_request_context("/"), patch.object(api_checkin, "_room_cuts", return_value=cuts):
            g.checkin_board, g.checkin_rssi_detail = board, detail
            g.checkin_rssi = None if not boards else round(max(b["median"] for b in boards.values()))
            result = api_checkin._rssi_gate(sess)
            if result is None:
                return None
            response, status = result
            return status, response.get_json()

    def gate(self, rssi, cut=-66, board="6601A", n=10):
        boards = None if rssi is None else {"6601A": {"n": n, "median": rssi, "max": rssi}}
        return self.run_gate(boards, {"6601A": cut} if cut is not None else {}, board)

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

    def test_every_board_measured_counts_samples_together(self):
        boards = {"6601A": {"n": 2, "median": -60, "max": -58}, "6601B": {"n": 2, "median": -64, "max": -62}}
        self.assertIsNone(self.run_gate(boards, {"6601A": -66, "6601B": -66}))
        self.assertIsNone(self.run_gate(boards, {"*": -66}))

    def test_only_the_measured_board_decides(self):
        # 12-04: 6601B reached the corridor (C3 -68), 6601A did not (-84).
        cuts = {"6601A": -77}
        corridor = {"6601A": {"n": 12, "median": -84, "max": -80}, "6601B": {"n": 20, "median": -68, "max": -65}}
        status, body = self.run_gate(corridor, cuts, board="6601B")
        self.assertEqual((status, body["error_code"]), (400, "rssi_outside"))
        seat = {"6601A": {"n": 12, "median": -75, "max": -70}, "6601B": {"n": 20, "median": -80, "max": -75}}
        self.assertIsNone(self.run_gate(seat, cuts, board="6601B"))
        door = {"6601A": {"n": 12, "median": -80, "max": -76}, "6601B": {"n": 20, "median": -60, "max": -58}}
        status, body = self.run_gate(door, cuts)
        self.assertEqual((body["error_code"], body["rssi_state"]), ("rssi_weak", "uncertain"))

    def test_measured_board_not_heard_is_uncertain(self):
        only_b = {"6601B": {"n": 20, "median": -55, "max": -50}}
        status, body = self.run_gate(only_b, {"6601A": -77}, board="6601B")
        self.assertEqual((status, body["error_code"], body["rssi_state"]), (400, "rssi_weak", "uncertain"))

    def test_few_adverts_of_the_measured_board(self):
        boards = {"6601A": {"n": 2, "median": -60, "max": -58}, "6601B": {"n": 30, "median": -60, "max": -58}}
        status, body = self.run_gate(boards, {"6601A": -77})
        self.assertEqual(body["rssi_state"], "few")

    def test_each_board_against_its_own_cut(self):
        boards = {"6601A": {"n": 10, "median": -76, "max": -70}, "6601B": {"n": 10, "median": -70, "max": -65}}
        self.assertIsNone(self.run_gate(boards, {"6601A": -77, "6601B": -66}))   # A is 1 dB above its cut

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


class RoomCutsTests(unittest.TestCase):
    def db(self, rows=None, error=None):
        fake = MagicMock()
        q = fake.table.return_value.select.return_value.eq.return_value.eq.return_value
        if error:
            q.execute.side_effect = error
        else:
            q.execute.return_value.data = rows
        return fake

    def test_measured_boards_of_the_room(self):
        rows = [{"ble_room_code": "6601A", "rssi_min": -77}, {"ble_room_code": "6601B", "rssi_min": None}]
        with patch.object(api_checkin, "supabase_admin", self.db(rows)):
            cuts = api_checkin._room_cuts({"beacons": {"room_name": "6601", "rssi_min": None}})
        self.assertEqual(cuts, {"6601A": -77})

    def test_room_without_any_cut(self):
        rows = [{"ble_room_code": "6602A", "rssi_min": None}]
        with patch.object(api_checkin, "supabase_admin", self.db(rows)):
            self.assertEqual(api_checkin._room_cuts({"beacons": {"room_name": "6602", "rssi_min": None}}), {})

    def test_unreadable_room_falls_back_to_the_class_board_for_all(self):
        with patch.object(api_checkin, "supabase_admin", self.db(error=RuntimeError("down"))):
            cuts = api_checkin._room_cuts({"beacons": {"room_name": "6601", "rssi_min": -66}})
        self.assertEqual(cuts, {"*": -66})
        self.assertEqual(api_checkin._room_cuts({"beacons": {}}), {})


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
        self.assertEqual([r["rssi_boards"] for r in rooms], [None, None])   # every board measured

    def test_room_card_names_the_measured_board(self):
        from app.routes import admin
        rooms = admin.board_rooms([
            {"room_name": "6601", "ble_room_code": "6601A", "rssi_min": -77},
            {"room_name": "6601", "ble_room_code": "6601B", "rssi_min": None}])
        self.assertEqual((rooms[0]["rssi_min"], rooms[0]["rssi_boards"]), (-77, ["6601A"]))


if __name__ == "__main__":
    unittest.main()
