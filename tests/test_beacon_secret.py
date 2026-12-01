import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flask import Flask

import app
from app.routes import admin, auth, student, teacher

STORED_SECRET = "ab" * 32
BEACON = {"id": "b1", "uuid": "u", "major": 1, "minor": 1, "room_name": "TEST-101",
          "ble_room_code": "TEST-101", "is_active": True,
          "ble_secret": STORED_SECRET}


class Database:
    """Answers the beacons/audit_logs queries these routes make; records writes."""

    def __init__(self):
        self.updates, self.inserts = [], []

    def table(self, name):
        query = Mock()
        for method in ["select", "eq", "order", "maybe_single"]:
            getattr(query, method).return_value = query
        query.update.side_effect = lambda row: self.updates.append((name, row)) or query
        query.insert.side_effect = lambda row: self.inserts.append((name, row)) or query
        rows = {"beacons": [dict(BEACON)]}.get(name, [])
        query.maybe_single.side_effect = lambda: (setattr(
            query.execute, "return_value", SimpleNamespace(data=rows[0] if rows else None)) or query)
        query.execute.return_value = SimpleNamespace(data=rows)
        return query


class BeaconSecretTests(unittest.TestCase):
    def setUp(self):
        templates = Path(admin.__file__).resolve().parents[1] / "templates"
        self.web = Flask(__name__, template_folder=str(templates))
        self.web.config.update(SECRET_KEY="test", RATELIMIT_ENABLED=False)
        app.limiter.init_app(self.web)
        self.web.register_blueprint(auth.auth_bp)
        self.web.register_blueprint(admin.admin_bp, url_prefix="/admin")
        self.web.register_blueprint(teacher.teacher_bp, url_prefix="/teacher")
        self.web.register_blueprint(student.student_bp, url_prefix="/student")
        self.db = Database()
        patcher = patch.object(admin, "supabase_admin", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = self.web.test_client()
        self.login("admin")

    def login(self, role):
        with self.client.session_transaction() as session:
            session.update(user_id="admin-1", user_role=role, csrf_token="csrf")

    def rotate(self, csrf="csrf"):
        return self.client.post("/admin/beacons/b1/ble-secret", data={"csrf_token": csrf})

    def test_list_page_never_contains_the_stored_secret(self):
        response = self.client.get("/admin/beacons")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertNotIn(STORED_SECRET, page)
        self.assertIn("ตั้งแล้ว", page)

    def test_rotation_stores_and_shows_a_new_64_hex_key_once(self):
        response = self.rotate()
        self.assertEqual(response.status_code, 200)
        (table, row), = self.db.updates
        self.assertEqual(table, "beacons")
        self.assertRegex(row["ble_secret"], r"^[0-9a-f]{64}$")
        self.assertNotEqual(row["ble_secret"], STORED_SECRET)
        self.assertIn(f'ROOM_SECRET_HEX[] = "{row["ble_secret"]}"', response.get_data(as_text=True))
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_audit_log_records_rotation_without_the_key(self):
        self.rotate()
        secret = self.db.updates[0][1]["ble_secret"]
        audits = [row for table, row in self.db.inserts if table == "audit_logs"]
        self.assertEqual(len(audits), 1)
        self.assertEqual(audits[0]["event_type"], "beacon_secret_rotated")
        self.assertNotIn(secret, repr(audits[0]))

    def test_rotation_requires_csrf(self):
        self.assertEqual(self.rotate(csrf="wrong").status_code, 403)
        self.assertEqual(self.db.updates, [])

    def test_only_admin_can_rotate(self):
        for role in ("teacher", "student"):
            self.login(role)
            response = self.rotate()
            self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.updates, [])

    def test_migration_constrains_the_key_format(self):
        sql = (Path(admin.__file__).resolve().parents[2]
               / "database/migrations/20260929_beacon_ble_secret.sql").read_text(encoding="utf-8")
        self.assertTrue(re.search(r"ble_secret ~ '\^\[0-9a-f\]\{64\}\$'", sql))


class Boards:
    """beacons table that filters by eq() and records writes (board form tests)."""

    def __init__(self, rows):
        self.rows, self.inserts, self.updates = rows, [], []

    def table(self, _name):
        db, filters, write = self, [], {}

        class Q:
            def select(self, *_):
                return self

            def order(self, *_, **__):
                return self

            def eq(self, k, v):
                filters.append((k, v))
                return self

            def insert(self, row):
                write["insert"] = row
                return self

            def update(self, row):
                write["update"] = row
                return self

            def execute(self):
                if "insert" in write:
                    db.inserts.append(write["insert"])
                elif "update" in write:
                    db.updates.append((write["update"], filters))
                return SimpleNamespace(data=[r for r in db.rows if all(r.get(k) == v for k, v in filters)])
        return Q()


class BoardFormTests(unittest.TestCase):
    """2026-12-01: the form asks only for what the boards use (room name, board code)."""

    def setUp(self):
        templates = Path(admin.__file__).resolve().parents[1] / "templates"
        self.web = Flask(__name__, template_folder=str(templates))
        self.web.config.update(SECRET_KEY="test", RATELIMIT_ENABLED=False)
        app.limiter.init_app(self.web)
        for bp, prefix in [(auth.auth_bp, None), (admin.admin_bp, "/admin"),
                           (teacher.teacher_bp, "/teacher"), (student.student_bp, "/student")]:
            self.web.register_blueprint(bp, url_prefix=prefix)
        self.db = Boards([dict(BEACON, room_name="6601", ble_room_code="6601A")])
        patcher = patch.object(admin, "supabase_admin", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = self.web.test_client()
        with self.client.session_transaction() as session:
            session.update(user_id="admin-1", user_role="admin", csrf_token="csrf")

    def post(self, path, **form):
        return self.client.post(path, data={"csrf_token": "csrf", **form})

    def test_page_has_no_old_ibeacon_fields(self):
        page = self.client.get("/admin/beacons").get_data(as_text=True)
        for gone in ('name="uuid"', 'name="major"', 'name="minor"', "Major / Minor"):
            self.assertNotIn(gone, page)
        self.assertIn('<option value="6601">', page)   # room names to pick from

    def test_rename_room_moves_every_board_of_the_room(self):
        self.post("/admin/beacons/rooms/rename", old_name="6601", new_name="  6601   ใหม่ ")
        (row, filters), = self.db.updates
        self.assertEqual(row, {"room_name": "6601 ใหม่"})
        self.assertEqual(filters, [("room_name", "6601")])
        self.assertIn("แก้ชื่อห้อง", self.client.get("/admin/beacons").get_data(as_text=True))

    def test_room_name_typed_with_the_thai_keyboard_on_is_refused(self):
        """2026-12-01: 'ุ6602' (a Thai vowel mark first) looked like 6602."""
        self.post("/admin/beacons/rooms/rename", old_name="6601", new_name="ุ6602")
        self.post("/admin/beacons/add", room_name="ุ6602", ble_room_code="6602B")
        self.assertEqual(self.db.updates, [])
        self.assertEqual(self.db.inserts, [])
        self.assertEqual(admin.clean_room_name(" ห้อง  6601 "), "ห้อง 6601")

    def test_add_fills_the_old_columns_itself(self):
        self.post("/admin/beacons/add", room_name="6601", ble_room_code="6601B")
        row = self.db.inserts[0]
        self.assertEqual((row["room_name"], row["ble_room_code"], row["major"], row["minor"]), ("6601", "6601B", 1, 1))
        self.assertEqual(len(row["uuid"]), 36)

    def test_a_board_code_is_used_once_and_fits_the_board(self):
        for code in ("6601A", "TOO-LONG-1", "66 01"):
            self.post("/admin/beacons/add", room_name="6601", ble_room_code=code)
        self.assertEqual(self.db.inserts, [])

    def test_edit_keeps_its_own_code_and_leaves_the_old_columns(self):
        self.post("/admin/beacons/b1/edit", room_name="6601", ble_room_code="6601A", is_active="on")
        change, _ = self.db.updates[0]
        self.assertEqual(change, {"room_name": "6601", "ble_room_code": "6601A", "is_active": True})


class BoardRoomsTests(unittest.TestCase):
    """The boards page groups boards by room and suggests the next code (2026-12-01)."""

    def rooms(self, *pairs):
        from app.routes.admin import board_rooms
        return board_rooms([{"room_name": r, "ble_room_code": c} for r, c in pairs])

    def test_grouped_by_room_with_the_next_letter(self):
        rooms = self.rooms(("6601", "6601B"), ("5205", "5205A"), ("6601", "6601A"))
        self.assertEqual([r["name"] for r in rooms], ["5205", "6601"])
        six = rooms[1]
        self.assertEqual([b["ble_room_code"] for b in six["boards"]], ["6601A", "6601B"])
        self.assertEqual(six["next_code"], "6601C")
        self.assertEqual(rooms[0]["next_code"], "5205B")

    def test_room_pickers_list_each_room_once(self):
        from app.routes.admin import one_board_per_room
        boards = [{"id": "b", "room_name": "6601", "ble_room_code": "6601B"},
                  {"id": "a", "room_name": "6601", "ble_room_code": "6601A"},
                  {"id": "c", "room_name": "5205", "ble_room_code": "5205A"}]
        self.assertEqual([b["id"] for b in one_board_per_room(boards)], ["c", "a"])

    def test_room_without_lettered_code_starts_at_a(self):
        self.assertEqual(self.rooms(("Lab 1", "TEST101"))[0]["next_code"], "Lab1A")

    def test_no_suggestion_when_too_long(self):
        self.assertEqual(self.rooms(("ห้องประชุมใหญ่", "BIG1"))[0]["next_code"], "")
        self.assertEqual(self.rooms(("ห้อง1", "R1A"))[0]["next_code"], "", "board codes are ASCII")


if __name__ == "__main__":
    unittest.main()
