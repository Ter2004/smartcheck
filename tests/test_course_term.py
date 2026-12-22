"""Courses belong to a term; the current term is the latest one that has started (Phase 19d, 2026-12-02)."""
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

from flask import Flask

from app.routes import admin
from app.services import academic

T1 = {"id": "t1", "name": "1/2569", "start_date": "2026-09-01", "weeks": 16}
T2 = {"id": "t2", "name": "2/2569", "start_date": "2027-01-04", "weeks": 16}
MAJOR = {"m-de": {"id": "m-de", "faculty_id": "f-coc", "code": "DE"}}


class PickCurrentTests(unittest.TestCase):
    def test_a_term_set_ahead_is_not_current_yet(self):
        rows = [T2, T1]                                   # newest first
        self.assertEqual(academic.pick_current(rows, date(2026, 12, 2))["id"], "t1")
        self.assertEqual(academic.pick_current(rows, date(2027, 1, 4))["id"], "t2")

    def test_no_term_started(self):
        self.assertIsNone(academic.pick_current([T2], date(2026, 12, 2)))
        self.assertIsNone(academic.pick_current([], date(2026, 12, 2)))


class CourseAddTests(unittest.TestCase):
    def add(self, form, terms=(T2, T1)):
        db = MagicMock()
        inserted = []
        db.table.return_value.insert.side_effect = lambda row: inserted.append(row) or MagicMock()
        web = Flask(__name__)
        web.secret_key = "test"
        with web.test_request_context("/admin/courses/add", method="POST", data=form), \
                patch.object(admin, "supabase_admin", db), \
                patch.object(admin, "_term_rows", return_value=list(terms)), \
                patch.object(academic, "catalog", return_value=([], MAJOR)), \
                patch.object(admin, "url_for", return_value="/admin/courses"), \
                patch.object(admin, "flash") as flash:
            admin.course_add.__wrapped__.__wrapped__.__wrapped__()
        return inserted, flash

    BASE = {"code": "977-909", "name": "Seminar", "teacher_id": "u1", "major_id": "m-de"}

    def test_course_joins_the_chosen_term_and_takes_its_semester(self):
        rows, _ = self.add({**self.BASE, "term_id": "t2", "semester": "1"})
        self.assertEqual((rows[0]["term_id"], rows[0]["semester"]), ("t2", 2))

    def test_unknown_term_adds_nothing(self):
        rows, flash = self.add({**self.BASE, "term_id": "nope"})
        self.assertEqual(rows, [])
        self.assertEqual(flash.call_args[0][1], "danger")

    def test_without_terms_the_semester_comes_from_the_form(self):
        rows, _ = self.add({**self.BASE, "semester": "3"}, terms=())
        self.assertEqual((rows[0]["term_id"], rows[0]["semester"]), (None, 3))


class SectionAddTests(unittest.TestCase):
    def test_new_sec_stays_in_the_parent_term(self):
        db = MagicMock()
        parent = {"code": "977-909", "name": "Seminar", "teacher_id": "u1", "semester": 2,
                  "term_id": "t2", "major_id": "m-de", "course_majors": []}
        db.table.return_value.select.return_value.eq.return_value.maybe_single.return_value \
            .execute.return_value.data = parent
        sibs = db.table.return_value.select.return_value.eq.return_value.eq.return_value.eq.return_value
        sibs.execute.return_value.data = [{"section": "1"}]
        inserted = []
        db.table.return_value.insert.side_effect = lambda row: inserted.append(row) or MagicMock()
        web = Flask(__name__)
        web.secret_key = "test"
        with web.test_request_context("/", method="POST"), \
                patch.object(admin, "supabase_admin", db), \
                patch.object(admin, "url_for", return_value="/admin/courses"), \
                patch.object(admin, "flash"):
            admin.section_add.__wrapped__.__wrapped__.__wrapped__("c1")
        self.assertEqual((inserted[0]["term_id"], inserted[0]["section"]), ("t2", "2"))
        # siblings are looked up by term, not by semester
        self.assertIn(unittest.mock.call("term_id", "t2"),
                      db.table.return_value.select.return_value.eq.return_value.eq.return_value.eq.call_args_list)


    def test_new_sec_returns_to_its_major_tab_and_marks_the_new_row(self):
        """After "+ เพิ่ม Sec" the page opens the course's faculty/major tab, not the first tab (2026-12-09)."""
        parent = {"code": "COC401", "name": "X", "teacher_id": "u1", "semester": 2,
                  "term_id": "t2", "major_id": "m-cs", "course_majors": []}
        courses, majors = MagicMock(), MagicMock()
        db = MagicMock()
        db.table.side_effect = lambda name: {"courses": courses, "majors": majors}.get(name, MagicMock())
        courses.select.return_value.eq.return_value.maybe_single.return_value.execute.return_value.data = parent
        courses.select.return_value.eq.return_value.eq.return_value.eq.return_value.execute.return_value.data = []
        courses.insert.return_value.execute.return_value.data = [{"id": "c-new"}]
        majors.select.return_value.eq.return_value.maybe_single.return_value.execute.return_value.data = {"faculty_id": "f-coc"}
        web = Flask(__name__)
        web.secret_key = "test"
        with web.test_request_context("/", method="POST"), \
                patch.object(admin, "supabase_admin", db), \
                patch.object(admin, "_set_shared_majors"), \
                patch.object(admin, "url_for", side_effect=lambda ep, **kw: "/admin/courses?" + "&".join(f"{k}={v}" for k, v in kw.items())), \
                patch.object(admin, "flash"):
            res = admin.section_add.__wrapped__.__wrapped__.__wrapped__("c1")
        self.assertEqual(res.location, "/admin/courses?term=t2&at=c-new#tab-f-coc.m-cs")


class PastTermTests(unittest.TestCase):
    """Looking back at past terms (Phase 22a, 2026-12-02)."""
    def test_started_terms_leave_out_one_set_ahead(self):
        with patch.object(academic, "_read_terms", return_value=[T2, T1]):
            self.assertEqual([t["id"] for t in academic.started_terms(None, date(2026, 12, 2))], ["t1"])
            self.assertEqual([t["id"] for t in academic.started_terms(None, date(2027, 1, 4))], ["t2", "t1"])

    def test_finished_after_the_last_class_day(self):
        self.assertFalse(academic.term_finished(T1, date(2026, 12, 21)))   # last class day
        self.assertTrue(academic.term_finished(T1, date(2026, 12, 22)))
        self.assertFalse(academic.term_finished(None, date(2026, 12, 22)))

    def test_past_term_shows_only_its_own_courses(self):
        loose = {"semester": 2, "term_id": None}           # not in any term yet
        past = {"id": "old", "name": "2/2568"}
        self.assertTrue(academic.in_term(loose, past))      # the scheduler's fallback
        self.assertFalse(academic.in_term(loose, past, strict=True))
        self.assertTrue(academic.in_term({"term_id": "old"}, past, strict=True))


if __name__ == "__main__":
    unittest.main()
