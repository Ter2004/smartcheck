"""Teacher codes: faculty number + English initials (2026-12-02)."""
import unittest

from app.services import academic

COC = {"id": "f-coc", "code": "CoC", "number": 1}


class TeacherCodeTests(unittest.TestCase):
    def test_faculty_number_and_initials(self):
        self.assertEqual(academic.new_teacher_code("Somchai Jaidee", COC, set()), ("01SJ", None))

    def test_middle_name_ignored_and_case_folded(self):
        self.assertEqual(academic.new_teacher_code("  somchai  m. jaidee ", COC, set())[0], "01SJ")

    def test_clash_gets_a_number_and_is_reserved(self):
        taken = {"01SJ"}
        self.assertEqual(academic.new_teacher_code("Sompong Jansri", COC, taken)[0], "01SJ2")
        self.assertEqual(academic.new_teacher_code("Sunee Jitdee", COC, taken)[0], "01SJ3")
        self.assertIn("01SJ3", taken)

    def test_needs_first_and_last_name_in_english(self):
        self.assertIsNone(academic.new_teacher_code("Somchai", COC, set())[0])
        self.assertIsNone(academic.new_teacher_code("สมชาย ใจดี", COC, set())[0])

    def test_needs_faculty_number(self):
        self.assertIsNone(academic.new_teacher_code("Somchai Jaidee", None, set())[0])

    def test_codes_fit_the_database_check(self):
        for code in ("01SJ", "01SJ2", "01SJ99"):
            self.assertRegex(code, academic.TEACHER_CODE)


    def test_teacher_faculty_from_the_code(self):
        faculties = [COC, {"id": "f-fis", "code": "FIS", "number": 3}]
        self.assertEqual(academic.teacher_faculty({"teacher_code": "03AB"}, faculties)["code"], "FIS")
        self.assertIsNone(academic.teacher_faculty({"teacher_code": "09AB"}, faculties))
        self.assertIsNone(academic.teacher_faculty({"student_id": "660105001"}, faculties))


    def test_titles_are_skipped(self):
        for name in ("Dr. Somchai Jaidee", "Asst. Prof. Dr. Somchai Jaidee", "Aj Somchai Jaidee"):
            self.assertEqual(academic.new_teacher_code(name, COC, set())[0], "01SJ", name)

    def test_names_are_english_only(self):
        self.assertEqual(academic.clean_name("  Somchai   O'Neil-Jaidee "), ("Somchai O'Neil-Jaidee", None))
        for bad in ("", "สมชาย ใจดี", "Somchai ใจดี", "1Somchai", "x" * 101):
            self.assertIsNone(academic.clean_name(bad)[0], bad)


if __name__ == "__main__":
    unittest.main()
