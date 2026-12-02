"""The current term's semester decides which courses run (19a, 2026-12-02)."""
import unittest
from datetime import date
from unittest.mock import Mock, patch

from app.services import academic, class_plan


class SemesterTests(unittest.TestCase):
    def test_semester_from_the_term_name(self):
        self.assertEqual(academic.term_semester("1/2569"), "1")
        self.assertEqual(academic.term_semester(" 2 / 2569"), "2")
        self.assertEqual(academic.term_semester("3/2569"), "3")
        self.assertIsNone(academic.term_semester("ภาคฤดูร้อน 2569"))
        self.assertIsNone(academic.term_semester(None))

    def test_in_semester(self):
        self.assertTrue(academic.in_semester({"semester": "1"}, "1"))
        self.assertFalse(academic.in_semester({"semester": "2"}, "1"))
        self.assertTrue(academic.in_semester({"semester": None}, "1"))   # unlabelled course still runs
        self.assertTrue(academic.in_semester({"semester": "2"}, None))   # no term: no filter

    def test_upcoming_leaves_out_other_semesters(self):
        db = Mock()
        with patch.object(class_plan, "read_all", return_value=[]) as read:
            rows = class_plan.upcoming(db, [{"id": "c2", "semester": "2"}],
                                       {"name": "1/2569", "start_date": "2026-09-01", "weeks": 16},
                                       date(2026, 12, 2))
        self.assertEqual(rows, [])
        read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
