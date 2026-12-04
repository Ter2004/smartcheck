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


def measured_cuts(db, room_name):
    """{board code: rssi_min} for the room's active boards that have a signal cut (Phase 31).

    Mirrors api_checkin._room_cuts but without the class-board fallback: it is only for the
    page's own early check. {} when the room has no cut or the read fails (the server still
    makes the real decision on /api/checkin). A board with no rssi_min is not measured.
    """
    if not room_name:
        return {}
    try:
        rows = (db.table("beacons").select("ble_room_code, rssi_min")
                .eq("room_name", room_name).eq("is_active", True).execute().data or [])
    except Exception:
        return {}
    return {r["ble_room_code"]: r["rssi_min"] for r in rows
            if r.get("ble_room_code") and r.get("rssi_min") is not None}


def sibling(db, beacon, code):
    """The active board of `beacon`'s room advertising `code`: {"id", "ble_secret"} or None."""
    room = (beacon or {}).get("room_name")
    if not room or not code:
        return None
    rows = (db.table("beacons").select("id, ble_secret")
            .eq("room_name", room).eq("ble_room_code", code).eq("is_active", True)
            .limit(1).execute().data or [])
    return rows[0] if rows else None
