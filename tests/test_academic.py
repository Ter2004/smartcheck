"""Phase 4a (2026-11-30): faculty / major / year filter, label and admin edit parsing."""
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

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


class YearFromIdTests(unittest.TestCase):
    """The year level comes from a new nine-digit ID's entry year (2026-12-01)."""

    def test_new_id_counts_from_the_entry_year(self):
        self.assertEqual(academic.year_of({"student_id": "660105001", "year_level": 1}, 2569), 4)
        self.assertEqual(academic.year_of({"student_id": "690101001"}, 2569), 1)
        self.assertEqual(academic.year_of({"student_id": "660105001"}, 2570), 5, "a year later: moves up")

    def test_old_id_keeps_the_stored_year(self):
        self.assertEqual(academic.year_of({"student_id": "001", "year_level": 3}, 2569), 3)
        self.assertIsNone(academic.year_of({"student_id": None}, 2569))

    def test_future_entry_year_has_no_level(self):
        self.assertIsNone(academic.year_of({"student_id": "700101001"}, 2569))

    def test_apply_years_marks_rows(self):
        rows = [{"users": {"student_id": "670105001", "year_level": None}}, {"users": None}]
        with patch.object(academic, "academic_year", return_value=2569):
            academic.apply_years(rows, key="users")
        self.assertEqual(rows[0]["users"]["year_level"], 3)
        self.assertTrue(rows[0]["users"]["year_from_id"])

    def test_academic_year_from_term_name_or_date(self):
        db = MagicMock()
        db.table.return_value.select.return_value.order.return_value.limit.return_value             .execute.return_value.data = [{"name": "2/2569"}]
        with patch.object(academic, "supabase_admin", db):
            self.assertEqual(academic.academic_year(date(2027, 2, 1)), 2569)
            db.table.side_effect = RuntimeError("no terms table")
            self.assertEqual(academic.academic_year(date(2027, 2, 1)), 2569)
            self.assertEqual(academic.academic_year(date(2027, 6, 1)), 2570)


class NewIdTests(unittest.TestCase):
    """CSV import gives a new student a nine-digit ID YY FF MM NNN (2026-12-01)."""
    DE = {"id": "m-de", "code": "DE", "number": 5, "faculty": {"code": "CoC", "number": 1}}

    def test_entry_year_sources(self):
        self.assertEqual(academic.entry_year({"entry_year": "2566"}, 2569), (2566, None))
        self.assertEqual(academic.entry_year({"entry_year": "66"}, 2569), (2566, None))
        self.assertEqual(academic.entry_year({"year_level": "4"}, 2569), (2566, None))
        self.assertEqual(academic.entry_year({}, 2569), (2569, None), "blank: a first-year student")
        self.assertIsNotNone(academic.entry_year({"entry_year": "1999"}, 2569)[1])
        self.assertIsNotNone(academic.entry_year({"entry_year": "x"}, 2569)[1])

    def test_ids_run_on_from_the_highest_used(self):
        taken = {"660105001", "660105007", "670105001", "001"}
        self.assertEqual(academic.new_student_id(2566, self.DE, taken), ("660105008", None))
        self.assertEqual(academic.new_student_id(2566, self.DE, taken), ("660105009", None))
        self.assertEqual(academic.new_student_id(2569, self.DE, taken), ("690105001", None))

    def test_major_without_number_is_rejected(self):
        major = dict(self.DE, number=None)
        self.assertIsNotNone(academic.new_student_id(2566, major, set())[1])
        self.assertIsNotNone(academic.new_student_id(2566, None, set())[1])


if __name__ == "__main__":
    unittest.main()
