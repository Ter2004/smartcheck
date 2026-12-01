"""Broadcast room board: payload vector shared with the firmware, freshness, proximity route."""
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flask import Flask

import app
from app.routes import api_checkin as route
from app.services import broadcast_beacon, proximity_receipt

KEY = bytes(range(32)).hex()
# Same bytes as selfTest() in firmware/smartcheck_broadcast/smartcheck_broadcast.ino.
FIRMWARE_VECTOR = "534301544553542d313031010203047b6919855429e731"


class PayloadTests(unittest.TestCase):
    def test_firmware_vector(self):
        self.assertEqual(broadcast_beacon.payload(KEY, "TEST-101", 0x01020304).hex(), FIRMWARE_VECTOR)
        self.assertEqual(broadcast_beacon.verify(KEY, "TEST-101", FIRMWARE_VECTOR), 0x01020304)

    def test_upper_case_hex_and_short_room_code(self):
        self.assertEqual(broadcast_beacon.verify(KEY, "TEST-101", FIRMWARE_VECTOR.upper()), 0x01020304)
        short = broadcast_beacon.payload(KEY, "R1", 9).hex()
        self.assertEqual(broadcast_beacon.verify(KEY, "R1", short), 9)

    def test_refused(self):
        tampered = bytearray(bytes.fromhex(FIRMWARE_VECTOR))
        tampered[-1] ^= 1
        other_room = broadcast_beacon.payload(KEY, "ROOM-202", 5).hex()
        for value in [tampered.hex(), FIRMWARE_VECTOR[:-2], "zz" * 23, None, 7,
                      "5344" + FIRMWARE_VECTOR[4:]]:
            self.assertIsNone(broadcast_beacon.verify(KEY, "TEST-101", value), value)
        self.assertIsNone(broadcast_beacon.verify("ff" * 32, "TEST-101", FIRMWARE_VECTOR))
        self.assertIsNone(broadcast_beacon.verify(None, "TEST-101", FIRMWARE_VECTOR))
        self.assertIsNone(broadcast_beacon.verify(KEY, "TEST-101", other_room))   # another room's board
        self.assertIsNone(broadcast_beacon.verify(KEY, None, FIRMWARE_VECTOR))


class Sightings:
    """In-memory broadcast_sightings with the query chains fresh() uses."""
    def __init__(self):
        self.rows = {}

    def table(self, name):
        assert name == "broadcast_sightings"
        return Query(self)


class Query:
    def __init__(self, db):
        self.db, self.filters, self.order_by, self.write, self.ranges = db, {}, None, None, []

    def select(self, *_):
        return self

    def eq(self, column, value):
        self.filters[column] = value
        return self

    def order(self, _column, desc=False):
        self.order_by = "desc" if desc else "asc"
        return self

    def gte(self, column, value):
        self.ranges.append((column, lambda v, x=value: v >= x))
        return self

    def lt(self, column, value):
        self.ranges.append((column, lambda v, x=value: v < x))
        return self

    def limit(self, *_):
        return self

    def maybe_single(self):
        return self

    def upsert(self, row, **_):
        self.write = row
        return self

    def execute(self):
        if self.write:
            self.db.rows.setdefault((self.write["beacon_id"], self.write["counter"]), self.write["first_seen_at"])
            return SimpleNamespace(data=None)
        beacon = self.filters["beacon_id"]
        if self.order_by:
            rows = [{"counter": c, "first_seen_at": t} for (b, c), t in self.db.rows.items() if b == beacon]
            rows = [r for r in rows if all(test(r[col]) for col, test in self.ranges)]
            rows.sort(key=lambda r: r["counter"], reverse=self.order_by == "desc")
            return SimpleNamespace(data=rows[:1])
        seen = self.db.rows.get((beacon, self.filters["counter"]))
        return SimpleNamespace(data={"first_seen_at": seen} if seen else None)


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self.db = Sightings()
        self.t0 = datetime(2026, 10, 27, 9, 0, tzinfo=timezone.utc)

    def fresh(self, counter, seconds):
        return broadcast_beacon.fresh(self.db, "b1", counter, now=self.t0 + timedelta(seconds=seconds))

    def test_whole_class_shares_one_code_within_the_window(self):
        self.assertTrue(self.fresh(100, 0))
        self.assertTrue(self.fresh(100, 5))
        self.assertTrue(self.fresh(100, 12))
        self.assertFalse(self.fresh(100, 13))          # replayed after the window

    def test_far_behind_newest_is_refused(self):
        self.assertTrue(self.fresh(100, 0))
        self.assertTrue(self.fresh(98, 1))             # 2 steps behind: a pre-scanned code
        self.assertFalse(self.fresh(97, 1))            # an old recording never seen before

    def test_quiet_room_relay_is_refused_by_the_boards_clock(self):
        # 2026-12-01: everyone checked in by 09:00:20; then nobody sends a code. A code
        # copied at 09:01:40 (counter 120) reaches home 25 s later, when the board shows 125.
        for second, counter in [(0, 100), (10, 102), (20, 104)]:
            self.assertTrue(self.fresh(counter, second))
        self.assertFalse(self.fresh(120, 125))         # never seen before, yet 5 steps late
        self.assertTrue(self.fresh(124, 125))          # a late student in the room: on time

    def test_the_clock_never_runs_ahead_of_a_phone_in_the_room(self):
        self.assertTrue(self.fresh(100, 4.9))          # first seen near the end of its 5 s
        self.assertTrue(self.fresh(110, 56))           # board shows 111 at worst; 1 step late

    def test_sightings_older_than_an_hour_set_no_clock(self):
        self.assertTrue(self.fresh(100, 0))
        self.assertTrue(self.fresh(700, 3700))         # the board was off: counter fell behind

    def test_boards_are_separate(self):
        self.assertTrue(self.fresh(100, 0))
        self.assertTrue(broadcast_beacon.fresh(self.db, "b2", 5, now=self.t0))


class Database:
    def table(self, name):
        query = Mock()
        for method in ["select", "eq", "maybe_single"]:
            getattr(query, method).return_value = query
        data = {
            "sessions": {"id": "s1", "course_id": "c1", "is_open": True, "beacon_id": "b1",
                         "beacons": {"ble_room_code": "TEST-101"}},
            "course_enrollments": [{"course_id": "c1"}],   # the student's courses
            "beacons": {"ble_secret": KEY},
        }.get(name)
        query.execute.return_value = SimpleNamespace(data=data)
        return query


class RouteTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(route, "supabase_admin", Database())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.is_fresh = True
        fresh = patch.object(broadcast_beacon, "fresh", side_effect=lambda *a, **k: self.is_fresh)
        fresh.start()
        self.addCleanup(fresh.stop)
        self.web = Flask(__name__)
        self.web.config.update(SECRET_KEY="test", RATELIMIT_ENABLED=False,
                               PROXIMITY_RECEIPT_SECRET="r" * 64,
                               CHECKIN_PROXIMITY_METHOD="broadcast")
        app.limiter.init_app(self.web)
        self.web.register_blueprint(route.api_checkin_bp)
        self.client = self.web.test_client()
        with self.client.session_transaction() as session:
            session.update(user_id="student", user_role="student", csrf_token="csrf")

    def prove(self, room="TEST-101", **body):
        return self.client.post("/api/checkin/proximity",
                                json={"session_id": "s1", "room_code": room, **body},
                                headers={"X-CSRF-Token": "csrf"})

    def test_board_code_gets_a_receipt_bound_to_broadcast(self):
        response = self.prove(broadcast_payload=FIRMWARE_VECTOR)
        self.assertEqual(response.status_code, 200, response.json)
        token = response.json["proximity_receipt"]
        self.assertIsNone(proximity_receipt.verify(token, "r" * 64, "student", "s1", "broadcast", "TEST-101"))
        self.assertEqual(proximity_receipt.verify(token, "r" * 64, "student", "s1", "ble", "TEST-101"),
                         "proximity_receipt_invalid")

    def test_room_code_alone_is_refused(self):
        response = self.prove()
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("proximity_receipt", response.json)

    def test_forged_or_stale_code_is_refused(self):
        forged = FIRMWARE_VECTOR[:-2] + "00"
        self.assertEqual(self.prove(broadcast_payload=forged).status_code, 400)
        self.is_fresh = False
        response = self.prove(broadcast_payload=FIRMWARE_VECTOR)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json["error_code"], "room_code_invalid")

    def test_wrong_room_is_refused(self):
        response = self.prove(room="ROOM-202", broadcast_payload=FIRMWARE_VECTOR)
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("proximity_receipt", response.json)

    def test_another_board_of_the_same_room_is_accepted_with_its_own_key(self):
        # 2026-12-01: room 6601 has boards 6601A and 6601B; the class is on 6601A.
        key_b = "ab" * 32
        code_b = broadcast_beacon.payload(key_b, "6601B", 77).hex()
        with patch("app.services.room_boards.sibling",
                   return_value={"id": "b2", "ble_secret": key_b}) as sibling:
            response = self.prove(room="6601B", broadcast_payload=code_b)
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(sibling.call_args.args[2], "6601B")
        self.assertEqual(broadcast_beacon.fresh.call_args.args[1:], ("b2", 77))   # board B's own clock

    def test_the_log_says_which_board_was_heard(self):
        key_b = "ab" * 32
        code_b = broadcast_beacon.payload(key_b, "6601B", 77).hex()
        with patch("app.services.room_boards.sibling", return_value={"id": "b2", "ble_secret": key_b}),                 self.assertLogs("smartcheck.checkin", level="INFO") as logs:
            self.prove(room="6601B", broadcast_payload=code_b)
        self.assertTrue(any('step=broadcast result=pass details={"board":"6601B"}' in line for line in logs.output))
        with self.assertLogs("smartcheck.checkin", level="INFO") as logs:
            self.prove(room="bad code with spaces", broadcast_payload=FIRMWARE_VECTOR)
        self.assertFalse(any("bad code" in line for line in logs.output), "a phone-sent value is not echoed")

    def test_a_board_of_the_same_room_cannot_sign_for_another(self):
        code = broadcast_beacon.payload(KEY, "6601B", 77).hex()   # signed with board A's key
        with patch("app.services.room_boards.sibling", return_value={"id": "b2", "ble_secret": "ab" * 32}):
            self.assertEqual(self.prove(room="6601B", broadcast_payload=code).status_code, 400)


class RoomBoardsTests(unittest.TestCase):
    """Boards whose room name is the same are one room (2026-12-01)."""
    BOARDS = [{"id": "a", "room_name": "6601", "ble_room_code": "6601A", "is_active": True},
              {"id": "b", "room_name": "6601", "ble_room_code": "6601B", "is_active": True},
              {"id": "c", "room_name": "6601", "ble_room_code": "6601C", "is_active": False},
              {"id": "d", "room_name": "6602", "ble_room_code": "6602A", "is_active": True}]

    def db(self):
        rows = self.BOARDS

        class Q:
            def __init__(self):
                self.tests = []

            def select(self, *_):
                return self

            def eq(self, k, v):
                self.tests.append(lambda r: r.get(k) == v)
                return self

            def in_(self, k, vs):
                self.tests.append(lambda r: r.get(k) in vs)
                return self

            def limit(self, _):
                return self

            def execute(self):
                return SimpleNamespace(data=[r for r in rows if all(t(r) for t in self.tests)])
        return SimpleNamespace(table=lambda _name: Q())

    def test_the_phone_listens_for_every_active_board_of_the_room(self):
        from app.services import room_boards
        a = self.BOARDS[0]
        by_room = room_boards.codes_by_room(self.db(), [a])
        self.assertEqual(room_boards.room_codes(a, by_room), "6601A,6601B")
        self.assertEqual(room_boards.room_codes(self.BOARDS[1], by_room), "6601B,6601A")   # own board first

    def test_only_an_active_board_of_the_same_room_counts(self):
        from app.services import room_boards
        a = self.BOARDS[0]
        self.assertEqual(room_boards.sibling(self.db(), a, "6601B")["id"], "b")
        self.assertIsNone(room_boards.sibling(self.db(), a, "6601C"))   # switched off
        self.assertIsNone(room_boards.sibling(self.db(), a, "6602A"))   # the room next door


if __name__ == "__main__":
    unittest.main()
