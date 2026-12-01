"""Phase 4a (2026-11-30): faculty / major / year filter, label and admin edit parsing."""
import unittest

from werkzeug.datastructures import MultiDict

from app.services import academic

FAC_COC = {"id": "f-coc", "code": "CoC", "name": "วิทยาลัยการคอมพิวเตอร์"}
FAC_FTE = {"id": "f-fte", "code": "FTE", "name": "คณะเทคโนโลยีและสิ่งแวดล้อม"}
MAJORS = {
    "m-se": {"id": "m-se", "faculty_id": "f-coc", "code": "SE", "faculty": FAC_COC},
    "m-coe-coc": {"id": "m-coe-coc", "faculty_id": "f-coc", "code": "COE", "faculty": FAC_COC},
    "m-coe-fte": {"id": "m-coe-fte", "faculty_id": "f-fte", "code": "COE", "faculty": FAC_FTE},
}


def flt(**kw):
    return academic.parse_filter(MultiDict(kw))


class FilterTests(unittest.TestCase):
    se3 = {"major_id": "m-se", "year_level": 3}
    coe_fte1 = {"major_id": "m-coe-fte", "year_level": 1}
    blank = {"major_id": None, "year_level": None}

    def test_empty_filter_is_inactive(self):
        self.assertFalse(academic.is_active(flt()))

    def test_faculty_filter_uses_the_major_s_faculty(self):
        f = flt(faculty="f-coc")
        self.assertTrue(academic.matches(self.se3, f, MAJORS))
        self.assertFalse(academic.matches(self.coe_fte1, f, MAJORS))
        self.assertFalse(academic.matches(self.blank, f, MAJORS))

    def test_same_major_code_in_two_faculties_is_kept_apart(self):
        f = flt(major="m-coe-coc")
        self.assertFalse(academic.matches(self.coe_fte1, f, MAJORS))

    def test_year_filter(self):
        self.assertTrue(academic.matches(self.se3, flt(year="3"), MAJORS))
        self.assertFalse(academic.matches(self.se3, flt(year="1"), MAJORS))

    def test_bad_year_is_ignored(self):
        self.assertIsNone(flt(year="9")["year"])
        self.assertIsNone(flt(year="x")["year"])


class LabelTests(unittest.TestCase):
    def test_full_label(self):
        self.assertEqual(academic.label({"major_id": "m-se", "year_level": 3}, MAJORS), "CoC · SE · ปี 3")

    def test_empty_label(self):
        self.assertEqual(academic.label({"major_id": None, "year_level": None}, MAJORS), "")


class UpdateTests(unittest.TestCase):
    def parse(self, **form):
        return academic.parse_update(MultiDict(form), MAJORS)

    def test_valid_update(self):
        self.assertEqual(self.parse(major_id="m-se", year_level="2"),
                         ({"major_id": "m-se", "year_level": 2}, None))

    def test_blank_clears_both(self):
        self.assertEqual(self.parse(major_id="", year_level=""),
                         ({"major_id": None, "year_level": None}, None))

    def test_unknown_major_rejected(self):
        self.assertIsNone(self.parse(major_id="nope")[0])

    def test_year_out_of_range_rejected(self):
        self.assertIsNone(self.parse(year_level="0")[0])
        self.assertIsNone(self.parse(year_level="9")[0])


CATALOG = [
    {"id": "f-coc", "code": "CoC", "majors": [{"id": "m-comp", "code": "COMP"}, {"id": "m-de", "code": "DE"}]},
    {"id": "f-fis", "code": "FIS", "majors": [{"id": "m-lccn", "code": "LC-CN"}]},
]


class CsvFieldTests(unittest.TestCase):
    def test_codes_match_without_case(self):
        self.assertEqual(academic.csv_fields({"faculty": "coc", "major": "comp", "year_level": "3"}, CATALOG),
                         ({"major_id": "m-comp", "year_level": 3}, None))

    def test_blank_columns_are_left_out(self):
        self.assertEqual(academic.csv_fields({"faculty": "", "major": "", "year_level": ""}, CATALOG), ({}, None))
        self.assertEqual(academic.csv_fields({}, CATALOG), ({}, None))

    def test_major_needs_its_faculty(self):
        self.assertIsNone(academic.csv_fields({"major": "COMP"}, CATALOG)[0])

    def test_major_in_another_faculty_is_rejected(self):
        fields, error = academic.csv_fields({"faculty": "FIS", "major": "COMP"}, CATALOG)
        self.assertIsNone(fields)
        self.assertIn("COMP", error)

    def test_bad_year_rejected(self):
        self.assertIsNone(academic.csv_fields({"year_level": "9"}, CATALOG)[0])

    def test_code_name_form(self):
        self.assertEqual(academic.parse_code_name({"code": " SE ", "name": "Software"}), ("SE", "Software", None))
        self.assertIsNotNone(academic.parse_code_name({"code": "S E", "name": "x"})[2])
        self.assertIsNotNone(academic.parse_code_name({"code": "", "name": "x"})[2])


class NumberTests(unittest.TestCase):
    """Two-digit faculty / major numbers for the new student ID (2026-12-01)."""

    def test_blank_number_means_next_free(self):
        self.assertEqual(academic.parse_number({"number": " "}), (None, None))

    def test_number_range(self):
        self.assertEqual(academic.parse_number({"number": "05"}), (5, None))
        self.assertIsNotNone(academic.parse_number({"number": "0"})[1])
        self.assertIsNotNone(academic.parse_number({"number": "100"})[1])
        self.assertIsNotNone(academic.parse_number({"number": "a1"})[1])

    def test_next_number_fills_the_first_gap(self):
        self.assertEqual(academic.next_number([]), 1)
        self.assertEqual(academic.next_number([{"number": 1}, {"number": 3}]), 2)
        self.assertEqual(academic.next_number([{"number": n} for n in range(1, 100)]), None)


if __name__ == "__main__":
    unittest.main()
