"""Student attendance page: attended out of the term's classes against the 70% exam rule (2026-12-01)."""
import unittest
from datetime import date, timedelta

from app.services.attendance_summary import MIN_ATTENDANCE_PCT, course_summary

TODAY = date(2026, 12, 1)
DATES = [date(2026, 9, 14) + timedelta(weeks=i) for i in range(16)]   # one class a week


def summary(codes):
    """codes per past week: p present, l late, e excused, a absent, x no class (holiday)."""
    by_date, marks = {}, {}
    for i, c in enumerate(codes):
        if c == "x":
            continue
        by_date[DATES[i]] = {"id": str(i), "is_open": False}
        if c != "a":
            marks[str(i)] = {"status": {"p": "present", "l": "late", "e": "excused"}[c]}
    return course_summary(DATES, by_date, marks, TODAY)


class CourseSummaryTests(unittest.TestCase):
    def test_rule_is_seventy_percent(self):
        self.assertEqual(MIN_ATTENDANCE_PCT, 70)

    def test_late_and_leave_count_as_attended(self):
        s = summary("plepllppppppp")   # 12 past weeks with a class... and one more
        self.assertEqual((s["present"], s["late"], s["excused"]), (8, 3, 1))
        self.assertEqual(s["attended"], 12)
        self.assertEqual(s["verdict"], "ok")

    def test_sixteen_classes_need_twelve_and_allow_four_absences(self):
        s = summary("pppppppppppa")   # 12 past, 4 upcoming
        self.assertEqual((s["total"], s["need"], s["absent"], s["upcoming"]), (16, 12, 1, 4))
        self.assertEqual(s["absences_left"], 3)
        self.assertEqual(s["verdict_text"], "ขาดได้อีก 3 ครั้ง")

    def test_one_absence_too_many_loses_the_exam(self):
        s = summary("aaaaappppppp")
        self.assertEqual(s["verdict"], "fail")
        self.assertEqual(s["verdict_text"], "ไม่มีสิทธิ์สอบ")

    def test_exactly_at_the_limit(self):
        self.assertEqual(summary("aaaappppppp")["verdict_text"], "ขาดอีกไม่ได้แล้ว")

    def test_a_past_day_without_a_class_is_not_counted(self):
        s = summary("ppxppppppppp")
        self.assertEqual(s["total"], 15)
        self.assertEqual([k["kind"] for k in s["classes"]][2], "noclass")

    def test_no_schedule_means_nothing_to_count(self):
        s = course_summary([], {}, {}, TODAY)
        self.assertEqual((s["total"], s["verdict"]), (0, "none"))


if __name__ == "__main__":
    unittest.main()
