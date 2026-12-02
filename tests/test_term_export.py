"""Whole-term Excel for the admin: a summary sheet and a sheet per course (Phase 22d, 2026-12-02)."""
import io
import unittest
from datetime import date

from openpyxl import load_workbook

from app.services import attendance_export as ax

TERM = {"id": "t1", "name": "1/2569", "start_date": "2026-09-01", "weeks": 16}
DATES = [date(2026, 9, 1), date(2026, 9, 8), date(2026, 9, 15)]
STUDENTS = [  # third date: no class held yet
    {"student_id": "660105001", "name": "A", "marks": [ax.ON_TIME, ax.LATE, ""]},
    {"student_id": "660105002", "name": "B", "marks": [ax.ABSENT, ax.ABSENT, ""]},
    {"student_id": "660105003", "name": "C", "marks": [ax.EXCUSED, ax.ON_TIME, ""]},
]


class TermExportTests(unittest.TestCase):
    def test_stats_from_the_marks(self):
        self.assertEqual(ax.course_stats(DATES, STUDENTS), {"held": 2, "avg": 67, "below": 1})
        self.assertEqual(ax.course_stats([], []), {"held": 0, "avg": None, "below": 0})

    def test_sheet_names_are_unique_and_valid(self):
        used = set()
        names = [ax._sheet_title(c, used) for c in (
            {"code": "977-101", "section": "1"}, {"code": "977-101", "section": "1"},
            {"code": "A/B:C?", "section": None})]
        self.assertEqual(names, ["977-101 s1", "977-101 s1~2", "A-B-C-"])

    def test_workbook_has_a_summary_then_one_sheet_per_course(self):
        items = [({"code": "977-101", "section": "1", "name": "Prog"}, "One Jaidee", DATES, STUDENTS),
                 ({"code": "977-102", "section": "2", "name": "=cmd()"}, None, DATES, STUDENTS)]
        wb = load_workbook(io.BytesIO(ax.build_term_workbook(TERM, items)))
        self.assertEqual(wb.sheetnames, ["สรุป", "977-101 s1", "977-102 s2"])
        summary = wb["สรุป"]
        self.assertEqual([c.value for c in summary[5]],
                         ["977-101", "1", "Prog", "One Jaidee", 3, 2, 67, 1])
        self.assertEqual(summary["C6"].data_type, "s")       # a name is never a formula
        self.assertEqual(wb["977-101 s1"]["A5"].value, "660105001")


if __name__ == "__main__":
    unittest.main()
