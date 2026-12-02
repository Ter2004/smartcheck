"""Scan log: every time the student app looks for the room board (Phase 23, 2026-12-02).

Written by POST /api/scan-log (app/routes/scan_log.py) and read by the admin page.
Logging only: nothing here decides a check-in, and a failed write is ignored.
"""
import logging
import re

_log = logging.getLogger("smartcheck.scan_log")

SOURCES = ("push", "dashboard", "checkin")
RESULTS = ("found", "prescan", "not_found", "wrong_room", "bluetooth_off", "location_off", "denied", "error")
# Thai words for the admin page.
SOURCE_TH = {"push": "แจ้งเตือน", "dashboard": "หน้าแรก", "checkin": "หน้าเช็คชื่อ"}
RESULT_TH = {"found": "เจอบอร์ด", "prescan": "ใช้รหัสจากหน้าแรก", "not_found": "ไม่เจอ",
             "wrong_room": "เจอบอร์ดห้องอื่น", "bluetooth_off": "บลูทูธปิด",
             "location_off": "ตำแหน่งปิด", "denied": "ไม่ได้ให้สิทธิ์", "error": "สแกนไม่ได้"}
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_ROOM = re.compile(r"^[A-Za-z0-9_-]{1,8}$")      # board room codes: TEST-101, 6601A
MAX_MS = 3_600_000


def _int(value, top):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= top
    return int(value) if ok else None


def clean(data):
    """The row to store from what the app sent, or None if it is not a scan report."""
    if not isinstance(data, dict):
        return None
    source, result = data.get("source"), data.get("result")
    if source not in SOURCES or result not in RESULTS:
        return None
    session_id = data.get("session_id")
    raw = data.get("detail") if isinstance(data.get("detail"), dict) else {}
    detail = {}
    for key in ("board", "other_room"):          # board: which of the room's boards was heard
        if isinstance(raw.get(key), str) and _ROOM.match(raw[key]):
            detail[key] = raw[key]
    for key, top in (("results", 100_000), ("unfiltered", 1)):
        if _int(raw.get(key), top) is not None:
            detail[key] = _int(raw.get(key), top)
    if raw.get("kind") in ("opened", "reminder"):
        detail["kind"] = raw["kind"]
    return {
        "session_id": session_id if isinstance(session_id, str) and _UUID.match(session_id) else None,
        "source": source,
        "result": result,
        "ms": _int(data.get("ms"), MAX_MS),
        "detail": detail or None,
    }


def record(db, user_id, row):
    """Store one cleaned row. Returns True when it was saved."""
    try:
        db.table("scan_logs").insert({**row, "user_id": user_id}).execute()
        return True
    except Exception as e:
        _log.warning("[SCAN_LOG] not saved: %s", type(e).__name__)
        return False
