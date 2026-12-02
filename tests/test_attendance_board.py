"""A check-in records which room board it used; the teacher sees it instead of the face score (2026-12-02)."""
import unittest
from unittest.mock import patch

from flask import Flask

from app.routes import api_checkin


class ReceiptBoardTests(unittest.TestCase):
    def board(self, data, method="broadcast"):
        web = Flask(__name__)
        web.config["CHECKIN_PROXIMITY_METHOD"] = method
        with web.test_request_context("/"):
            with patch.object(api_checkin, "_via_code", return_value=False):
                return api_checkin._receipt_board(data)

    def test_broadcast_check_in_keeps_the_board_code(self):
        self.assertEqual(self.board({"room_code": "6601B"}), "6601B")

    def test_other_methods_and_odd_codes_keep_nothing(self):
        self.assertIsNone(self.board({"room_code": "6601B"}, method="totp"))
        self.assertIsNone(self.board({"room_code": "<b>x</b>"}))
        self.assertIsNone(self.board({"room_code": None}))
        self.assertIsNone(self.board({}))

    def test_teacher_code_check_in_has_no_board(self):
        web = Flask(__name__)
        web.config["CHECKIN_PROXIMITY_METHOD"] = "broadcast"
        with web.test_request_context("/"), patch.object(api_checkin, "_via_code", return_value=True):
            self.assertIsNone(api_checkin._receipt_board({"room_code": "6601B"}))


if __name__ == "__main__":
    unittest.main()
