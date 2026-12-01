"""Teacher codes: major number + English initials (2026-12-02)."""
import unittest

from app.services import academic

DE = {"number": 5, "faculty": {"number": 1}}


class TeacherCodeTests(unittest.TestCase):
    def test_major_number_and_initials(self):
        self.assertEqual(academic.new_teacher_code("Somchai Jaidee", DE, set()), ("05SJ", None))

    def test_middle_name_ignored_and_case_folded(self):
        self.assertEqual(academic.new_teacher_code("  somchai  m. jaidee ", DE, set())[0], "05SJ")

    def test_clash_gets_a_number_and_is_reserved(self):
        taken = {"05SJ"}
        self.assertEqual(academic.new_teacher_code("Sompong Jansri", DE, taken)[0], "05SJ2")
        self.assertEqual(academic.new_teacher_code("Sunee Jitdee", DE, taken)[0], "05SJ3")
        self.assertIn("05SJ3", taken)

    def test_needs_first_and_last_name_in_english(self):
        self.assertIsNone(academic.new_teacher_code("Somchai", DE, set())[0])
        self.assertIsNone(academic.new_teacher_code("สมชาย ใจดี", DE, set())[0])

    def test_needs_major_number(self):
        self.assertIsNone(academic.new_teacher_code("Somchai Jaidee", None, set())[0])

    def test_codes_fit_the_database_check(self):
        for code in ("05SJ", "05SJ2", "05SJ99"):
            self.assertRegex(code, academic.TEACHER_CODE)


if __name__ == "__main__":
    unittest.main()
