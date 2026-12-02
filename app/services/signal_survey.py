"""One-off signal survey of room 6601 (Phase 24, 2026-12-02).

The admin walks the room with the Android app, taps a seat on the floor plan, and the
phone listens for the room boards for a few seconds. Each result is one JSON line in
instance/signal_survey.jsonl; tapping the same seat again adds a newer line.
Testing only: no database table, nothing for students.
"""
import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone

ROOM = "6601"
FILE = "signal_survey.jsonl"
SCAN_MS = 8000
FAST_MS = 3000            # heard within this = green, like the dashboard pill
IMAGE_W, IMAGE_H = 1322, 1190
BOARDS = [{"t": "A · 1.98 ม.", "x": 650, "y": 1040}, {"t": "B", "x": 1118, "y": 300}]
STATUSES = ("ok", "slow", "no", "error")
_CODE = re.compile(r"^[A-Za-z0-9_-]{1,8}$")
_ERRORS = ("not_app", "denied", "bluetooth_off", "location_off", "error")
_lock = threading.Lock()


def _points():
    cols, rows = [290, 415, 540, 785, 910, 1035], [385, 525, 665, 805, 945]
    out = []
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            side = "ซ้าย" if c < 3 else "ขวา"
            out.append({"id": str(r * 6 + c + 1), "x": x, "y": y,
                        "name": f"ที่นั่ง แถว {r + 1} {side} ตัวที่ {c % 3 + 1}"})
    out += [
        {"id": "F", "x": 660, "y": 245, "name": "หน้าห้อง กลาง (หน้าจอ)"},
        {"id": "FL", "x": 200, "y": 140, "name": "มุมหน้าซ้าย"},
        {"id": "BL", "x": 190, "y": 1010, "name": "มุมหลังซ้าย"},
        {"id": "BR", "x": 1070, "y": 1010, "name": "มุมหลังขวา"},
        {"id": "M", "x": 660, "y": 735, "name": "ทางเดินกลาง"},
        {"id": "O1", "x": 45, "y": 330, "name": "นอกประตูหน้า"},
        {"id": "O2", "x": 45, "y": 900, "name": "นอกประตูหลัง"},
    ]
    return out


POINTS = _points()
POINT_IDS = {p["id"] for p in POINTS}


def _int(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(low, min(high, int(value)))


def status_of(boards, error=None):
    """Green when a board of this room was heard within FAST_MS, amber later, red never."""
    if error:
        return "error"
    times = [b["first_ms"] for b in boards if b["code"].startswith(ROOM) and b["first_ms"] is not None]
    if not times:
        return "no"
    return "ok" if min(times) <= FAST_MS else "slow"


def clean(data):
    """The stored row from the phone's report, or None when it is not one."""
    if not isinstance(data, dict) or data.get("point") not in POINT_IDS:
        return None
    error = data.get("error")
    if error is not None and error not in _ERRORS:
        return None
    boards = []
    for b in (data.get("boards") or [])[:8] if isinstance(data.get("boards"), list) else []:
        if not isinstance(b, dict) or not isinstance(b.get("code"), str) or not _CODE.match(b["code"]):
            continue
        boards.append({"code": b["code"], "n": _int(b.get("n"), 0, 100000) or 0,
                       "first_ms": _int(b.get("first_ms"), 0, 600000),
                       "best": _int(b.get("best"), -127, 20), "avg": _int(b.get("avg"), -127, 20)})
    boards.sort(key=lambda b: b["code"])
    at = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    return {"at": at, "point": data["point"], "status": status_of(boards, error), "error": error,
            "scan_ms": _int(data.get("scan_ms"), 0, 60000), "unfiltered": data.get("unfiltered") is True,
            "boards": boards}


def path(instance_dir):
    return os.path.join(instance_dir, FILE)


def append(instance_dir, row):
    os.makedirs(instance_dir, exist_ok=True)
    with _lock, open(path(instance_dir), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def deleted(point):
    """A line that takes one point's result off the plan (a wrong tap); earlier lines stay in the file."""
    if point not in POINT_IDS:
        return None
    at = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    return {"at": at, "point": point, "deleted": True}


def latest(instance_dir):
    """{point id: newest row, with 'tries' = how many times the point was scanned}.
    A 'deleted' line takes the point off until it is scanned again."""
    out, tries = {}, {}
    try:
        with open(path(instance_dir), encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or row.get("point") not in POINT_IDS:
                    continue
                if row.get("deleted"):
                    out.pop(row["point"], None)
                    continue
                tries[row["point"]] = tries.get(row["point"], 0) + 1
                row["tries"] = tries[row["point"]]
                out[row["point"]] = row
    except FileNotFoundError:
        pass
    return out


def archive(instance_dir):
    """Start a new round: the old file is renamed, never deleted. Returns the new name or None."""
    src = path(instance_dir)
    with _lock:
        if not os.path.exists(src):
            return None
        stamp = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d-%H%M%S")
        dst = os.path.join(instance_dir, f"signal_survey-{stamp}.jsonl")
        os.replace(src, dst)
        return os.path.basename(dst)
