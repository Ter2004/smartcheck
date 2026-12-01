"""Several room boards in one room (2026-12-01).

Boards whose room name is the same are one room: room 6601 can have boards 6601A and
6601B, and a big room gets another board by adding one with the same room name. A class
still points at one board; a student may check in with whichever board of that room
the phone hears. Every board keeps its own key and its own counter clock.
"""


def _active_boards(db, room_names):
    names = sorted({n for n in room_names if n})
    if not names:
        return []
    return (db.table("beacons").select("id, room_name, ble_room_code")
            .in_("room_name", names).eq("is_active", True).execute().data or [])


def codes_by_room(db, beacons):
    """{room name: [board codes]} for these boards' rooms; each board's own code comes first."""
    by_room = {}
    for b in _active_boards(db, [(b or {}).get("room_name") for b in beacons]):
        code = (b.get("ble_room_code") or "").strip()
        if code:
            by_room.setdefault(b["room_name"], []).append(code)
    return {name: sorted(codes) for name, codes in by_room.items()}


def room_codes(beacon, by_room):
    """Comma-separated codes the phone may hear for a class on `beacon` (its own first)."""
    beacon = beacon or {}
    own = (beacon.get("ble_room_code") or "").strip()
    others = [c for c in by_room.get(beacon.get("room_name"), []) if c != own]
    return ",".join(([own] if own else []) + others)


def sibling(db, beacon, code):
    """The active board of `beacon`'s room advertising `code`: {"id", "ble_secret"} or None."""
    room = (beacon or {}).get("room_name")
    if not room or not code:
        return None
    rows = (db.table("beacons").select("id, ble_secret")
            .eq("room_name", room).eq("ble_room_code", code).eq("is_active", True)
            .limit(1).execute().data or [])
    return rows[0] if rows else None
