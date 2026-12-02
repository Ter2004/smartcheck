"""A new term gets its courses: waiting ones join, last year's are copied without students (Phase 19e, 2026-12-02)."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.routes import admin


class FakeQuery:
    def __init__(self, db, table):
        self.db, self.table, self.filters, self.op, self.payload = db, table, [], "select", None

    def select(self, *_):
        return self

    def update(self, values):
        self.op, self.payload = "update", values
        return self

    def insert(self, rows):
        self.op, self.payload = "insert", rows
        return self

    def delete(self):
        self.op = "delete"
        return self

    def eq(self, col, val):
        self.filters.append(lambda r: r.get(col) == val)
        return self

    def is_(self, col, _null):
        self.filters.append(lambda r: r.get(col) is None)
        return self

    def in_(self, col, vals):
        self.filters.append(lambda r: r.get(col) in vals)
        return self

    def order(self, *_a, **_k):
        return self

    def execute(self):
        rows = self.db.tables.setdefault(self.table, [])
        if self.op == "insert":
            new = self.payload if isinstance(self.payload, list) else [self.payload]
            out = []
            for r in new:
                r = dict(r, id=r.get("id") or f"{self.table}-{len(rows) + 1}")
                rows.append(r)
                out.append(r)
            return SimpleNamespace(data=out)
        hit = [r for r in rows if all(f(r) for f in self.filters)]
        if self.op == "update":
            for r in hit:
                r.update(self.payload)
        elif self.op == "delete":
            self.db.tables[self.table] = [r for r in rows if r not in hit]
            return SimpleNamespace(data=hit)
        if self.table == "courses" and self.op == "select":
            hit = [dict(r, users={"is_active": self.db.active.get(r["teacher_id"], True)},
                        course_majors=[m for m in self.db.tables.get("course_majors", [])
                                       if m["course_id"] == r["id"]],
                        schedules=[{k: s[k] for k in ("day_of_week", "start_time", "end_time", "beacon_id")}
                                   for s in self.db.tables.get("schedules", [])
                                   if s["course_id"] == r["id"]])
                   for r in hit]
        return SimpleNamespace(data=hit)


class FakeDB:
    def __init__(self, tables, active=None):
        self.tables, self.active = tables, active or {}

    def table(self, name):
        return FakeQuery(self, name)


def _db():
    return FakeDB({
        "terms": [{"id": "old", "name": "2/2568"}, {"id": "t1", "name": "1/2569"}],
        "courses": [
            {"id": "c1", "code": "977-101", "name": "A", "teacher_id": "u1", "semester": 2,
             "section": "1", "major_id": "m1", "term_id": "old", "is_active": True},
            {"id": "c2", "code": "977-102", "name": "B", "teacher_id": "gone", "semester": 2,
             "section": "1", "major_id": "m1", "term_id": "old", "is_active": True},
            {"id": "c3", "code": "977-909", "name": "C", "teacher_id": "u1", "semester": 2,
             "section": "1", "major_id": "m1", "term_id": None, "is_active": True},
            {"id": "c4", "code": "977-201", "name": "D", "teacher_id": "u1", "semester": 1,
             "section": "1", "major_id": "m1", "term_id": "t1", "is_active": True},
        ],
        "course_majors": [{"course_id": "c1", "major_id": "m2"}],
        "schedules": [{"id": "s1", "course_id": "c1", "day_of_week": 0, "start_time": "09:00",
                       "end_time": "12:00", "beacon_id": "b1"}],
        "course_enrollments": [{"course_id": "c1", "student_id": "st1"}],
    }, active={"gone": False})


class FillTermTests(unittest.TestCase):
    NEW = {"id": "t2", "name": "2/2569"}

    def test_waiting_course_joins_and_last_year_is_copied(self):
        db = _db()
        with patch.object(admin, "supabase_admin", db):
            result = admin._fill_term(self.NEW)
        self.assertEqual(result, (1, 1, 1, "2/2568"))
        self.assertEqual(next(c for c in db.tables["courses"] if c["id"] == "c3")["term_id"], "t2")
        copy = [c for c in db.tables["courses"] if c["term_id"] == "t2" and c["id"] != "c3"]
        self.assertEqual([c["code"] for c in copy], ["977-101"])
        new_id = copy[0]["id"]
        self.assertIn((new_id, "m2"), [(m["course_id"], m["major_id"]) for m in db.tables["course_majors"]])
        slot = [s for s in db.tables["schedules"] if s["course_id"] == new_id]
        self.assertEqual((slot[0]["day_of_week"], slot[0]["beacon_id"]), (0, "b1"))
        # no students come along; the old term is untouched
        self.assertEqual(db.tables["course_enrollments"], [{"course_id": "c1", "student_id": "st1"}])
        self.assertEqual(next(c for c in db.tables["courses"] if c["id"] == "c1")["term_id"], "old")

    def test_no_copy_only_attaches(self):
        db = _db()
        with patch.object(admin, "supabase_admin", db):
            self.assertEqual(admin._fill_term(self.NEW, copy=False), (1, 0, 0, "2/2568"))
        self.assertEqual(len(db.tables["courses"]), 4)

    def test_other_semester_is_left_alone(self):
        db = _db()
        with patch.object(admin, "supabase_admin", db):
            attached, copied, *_ = admin._fill_term({"id": "t3", "name": "3/2569"})
        self.assertEqual((attached, copied), (0, 0))

    def test_term_name_format(self):
        for ok in ("1/2569", "3/2570"):
            self.assertTrue(admin._TERM_NAME.fullmatch(ok))
        for bad in ("4/2569", "1-2569", "ภาค 1/2569", "1/69"):
            self.assertFalse(admin._TERM_NAME.fullmatch(bad))


if __name__ == "__main__":
    unittest.main()
