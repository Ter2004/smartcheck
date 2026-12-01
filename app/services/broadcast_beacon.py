"""Broadcast room board (firmware/smartcheck_broadcast): signed rolling counter.

The board accepts no connections; every phone in the room reads the same
advertisement at once. Manufacturer data payload (23 bytes, after company ID 0xFFFF):

    "SC" | version 0x01 | board id (8 bytes, ble_room_code padded with 0x00)
    | counter (4 bytes, big-endian)
    | HMAC-SHA256(room key, CONTEXT || board id || counter)[:8]

The board has no clock: its counter steps every 5 s and only moves forward, even
across reboots. The server records when each counter was first seen for a board.
A counter is accepted only within FRESH_SECONDS of that first sighting and only if
it is not more than MAX_BEHIND steps older than the newest counter seen for the
board, so a recording replayed later is refused.

A counter no student has submitted yet counts as "first seen" when it arrives, so a
code copied in a quiet room and sent home would pass the checks above. The server
therefore also keeps the board's clock: from an earlier sighting in the last hour
(counter c first seen at t) the board must now show at least c + (now - t) / 5, and a
counter more than MAX_BEHIND steps behind that is a recording (2026-12-01, relay
simulation). A copy sent on by a program within a few seconds still passes; the face
check still applies.
"""
import hashlib
import hmac
import logging
import struct
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from app.services.request_performance import ContextPool

_reads = ContextPool(ThreadPoolExecutor(max_workers=8, thread_name_prefix="sighting-read"))

CONTEXT = b"smartcheck-bcast-v1"   # must match the firmware
VERSION = 0x01
BOARD_ID_LEN = 8
MAC_LEN = 8
PAYLOAD_LEN = 2 + 1 + BOARD_ID_LEN + 4 + MAC_LEN   # 23
FRESH_SECONDS = 12                 # a phone in the room sends a code at most ~6.5 s old
MAX_BEHIND = 2                     # counters (5 s each) behind the newest one / the board's clock
STEP_SECONDS = 5                   # firmware COUNTER_STEP_MS
ANCHOR_STEPS = 720                 # an hour; the firmware jumps further than this on a reboot
TABLE = "broadcast_sightings"
_log = logging.getLogger(__name__)


def _board_id(room_code):
    raw = room_code.encode("ascii")
    if not 1 <= len(raw) <= BOARD_ID_LEN:
        raise ValueError("room code must be 1-8 ASCII characters")
    return raw.ljust(BOARD_ID_LEN, b"\0")


def payload(secret_hex, room_code, counter):
    """The 23 bytes the board advertises for `counter` (also used by tests)."""
    head = b"SC" + bytes([VERSION]) + _board_id(room_code) + struct.pack(">I", counter & 0xFFFFFFFF)
    mac = hmac.new(bytes.fromhex(secret_hex), CONTEXT + head[3:], hashlib.sha256).digest()[:MAC_LEN]
    return head + mac


def parse(value):
    """(room_code, counter, raw) from a hex payload, or None if it is not a broadcast payload."""
    if not isinstance(value, str) or len(value) != 2 * PAYLOAD_LEN:
        return None
    try:
        raw = bytes.fromhex(value)
    except ValueError:
        return None
    if raw[:2] != b"SC" or raw[2] != VERSION:
        return None
    try:
        room = raw[3:3 + BOARD_ID_LEN].rstrip(b"\0").decode("ascii")
    except UnicodeDecodeError:
        return None
    if not room:
        return None
    counter = struct.unpack(">I", raw[3 + BOARD_ID_LEN:3 + BOARD_ID_LEN + 4])[0]
    return room, counter, raw


def verify(secret_hex, room_code, value):
    """The counter if `value` is this room's board signing for `room_code`, else None."""
    parsed = parse(value)
    if not parsed or not secret_hex or not isinstance(room_code, str):
        return None
    room, counter, raw = parsed
    if room != room_code.strip():
        return None
    try:
        expected = payload(secret_hex, room, counter)
    except ValueError:
        return None
    return counter if hmac.compare_digest(expected, raw) else None


def fresh(client, beacon_id, counter, now=None):
    """True if this board's counter is recent (records first sightings)."""
    now = now or datetime.now(timezone.utc)
    # The newest-counter read runs beside the write instead of before it: three round
    # trips one after another (~125 ms each, on every student's proximity check)
    # become one, or two when the counter was already seen. A counter that turns out
    # too old is now recorded as well; it stays refused, because the newest only grows.
    newest_read = _reads.submit(lambda: (
        client.table(TABLE).select("counter").eq("beacon_id", beacon_id)
        .order("counter", desc=True).limit(1).execute()))
    # The oldest earlier counter seen in the last hour gives the board's clock.
    anchor_read = _reads.submit(lambda: (
        client.table(TABLE).select("counter, first_seen_at").eq("beacon_id", beacon_id)
        .gte("counter", counter - ANCHOR_STEPS).lt("counter", counter)
        .gte("first_seen_at", (now - timedelta(seconds=ANCHOR_STEPS * STEP_SECONDS)).isoformat())
        .order("counter").limit(1).execute()))
    written = client.table(TABLE).upsert(
        {"beacon_id": beacon_id, "counter": counter, "first_seen_at": now.isoformat()},
        on_conflict="beacon_id,counter", ignore_duplicates=True).execute()
    newest = newest_read.result()
    rows = (newest.data if newest else None) or []
    if rows and counter < int(rows[0]["counter"]) - MAX_BEHIND:
        return False
    on_air = _on_air(anchor_read.result(), now)
    if on_air is not None and counter < on_air - MAX_BEHIND:
        _log.warning("[BROADCAST] counter %d steps behind the board's clock", on_air - counter)
        return False
    inserted = written.data if written else None
    if isinstance(inserted, list) and inserted and isinstance(inserted[0], dict):
        first = inserted[0]   # the write returns the row only when this call recorded it
    else:
        row = (client.table(TABLE).select("first_seen_at")
               .eq("beacon_id", beacon_id).eq("counter", counter).maybe_single().execute())
        first = (row.data if row else None) or {}
    if not first.get("first_seen_at"):
        return False
    seen = _time(first["first_seen_at"])
    return timedelta(seconds=-2) <= now - seen <= timedelta(seconds=FRESH_SECONDS)


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _on_air(result, now):
    """The lowest counter the board can be showing now, from an earlier sighting; or None.

    A sighting is never earlier than the counter went on air, so this never runs ahead
    of the board."""
    rows = (result.data if result else None) or []
    row = rows[0] if rows and isinstance(rows[0], dict) else None
    if not row or not row.get("first_seen_at"):
        return None
    return int(row["counter"]) + int((now - _time(row["first_seen_at"])).total_seconds() // STEP_SECONDS)
