"""Teacher codes: firstname.lastname from the English name (2026-12-02)."""
import unittest

from app.services import academic

COC = {"id": "f-coc", "code": "CoC", "number": 1}


class TeacherCodeTests(unittest.TestCase):
    def test_first_and_last_name(self):
        self.assertEqual(academic.new_teacher_code("Somchai Jaidee", set()), ("somchai.jaidee", None))

    def test_middle_name_ignored_and_case_folded(self):
        self.assertEqual(academic.new_teacher_code("  SOMCHAI  m. Jaidee ", set())[0], "somchai.jaidee")

    def test_same_first_name_other_surname_does_not_clash(self):
        taken = {"thanin.thongdee"}
        self.assertEqual(academic.new_teacher_code("Thanin Thailand", taken)[0], "thanin.thailand")

    def test_same_full_name_gets_a_number_and_is_reserved(self):
        taken = {"Thanin.Thongdee"}                  # any case counts as taken
        self.assertEqual(academic.new_teacher_code("Thanin Thongdee", taken)[0], "thanin.thongdee2")
        self.assertEqual(academic.new_teacher_code("Thanin Thongdee", taken)[0], "thanin.thongdee3")
        self.assertIn("thanin.thongdee3", taken)

    def test_letters_only(self):
        self.assertEqual(academic.new_teacher_code("Mary-Jane O'Neil", set())[0], "maryjane.oneil")

    def test_needs_first_and_last_name_in_english(self):
        self.assertIsNone(academic.new_teacher_code("Somchai", set())[0])
        self.assertIsNone(academic.new_teacher_code("สมชาย ใจดี", set())[0])
        self.assertIsNone(academic.new_teacher_code("Dr. Somchai", set())[0])

    def test_codes_fit_the_database_check(self):
        for code in ("somchai.jaidee", "thanin.thongdee2", "a.b99"):
            self.assertRegex(code, academic.TEACHER_CODE)
        for code in ("01SJ", "Somchai.Jaidee", "somchai", "somchai.jaidee100"):
            self.assertNotRegex(code, academic.TEACHER_CODE)

    def test_teacher_faculty_is_stored(self):
        faculties = [COC, {"id": "f-fis", "code": "FIS", "number": 3}]
        self.assertEqual(academic.teacher_faculty({"faculty_id": "f-fis"}, faculties)["code"], "FIS")
        self.assertIsNone(academic.teacher_faculty({"faculty_id": "gone"}, faculties))
        self.assertIsNone(academic.teacher_faculty({"teacher_code": "01SJ"}, faculties))

    def test_titles_are_skipped(self):
        for name in ("Dr. Somchai Jaidee", "Asst. Prof. Dr. Somchai Jaidee", "Aj Somchai Jaidee"):
            self.assertEqual(academic.new_teacher_code(name, set())[0], "somchai.jaidee", name)

    def test_names_are_english_only(self):
        self.assertEqual(academic.clean_name("  Somchai   O'Neil-Jaidee "), ("Somchai O'Neil-Jaidee", None))
        for bad in ("", "สมชาย ใจดี", "Somchai ใจดี", "1Somchai", "x" * 101):
            self.assertIsNone(academic.clean_name(bad)[0], bad)


if __name__ == "__main__":
    unittest.main()
