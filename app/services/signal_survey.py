"""Signal survey of room 6601 (Phase 24, 2026-12-02; calibration v2 Phase 25, 2026-12-03).

The admin walks the room with the Android app, taps a seat on the floor plan, and the
phone listens for the room boards for a few seconds. Each result is one JSON line in
instance/signal_survey.jsonl; tapping the same seat again adds a newer line.

v2 (calibration): the phone also sends every RSSI sample it heard, and the round's
settings (TX power, antenna, door, people in the room, phone, calibrate/validate).
The server works out the statistics itself from the samples. Rows written before v2
have no samples and still read the same. CSV export for the report and
scripts/rssi_eval.py. Testing only: no database table, nothing for students, and
nothing here changes how a check-in is decided.
"""
import csv
import io
import json
import math
import os
import re
import statistics
import threading
from datetime import datetime, timedelta, timezone

ROOM = "6601"
FILE = "signal_survey.jsonl"
SCAN_MS = 8000
SCAN_CHOICES = (8000, 30000, 60000)  # 8 s like round 1; 30-60 s for calibration
MAX_SCAN_MS = 70000
FAST_MS = 3000            # heard within this = green, like the dashboard pill
MAX_SAMPLES = 1500        # per board per scan: 60 s at ~25 adverts/s heard is plenty
IMAGE_W, IMAGE_H = 1322, 1190
# Where the boards are on the plan. The admin can move them on the page (Phase 30,
# 2026-12-04): the positions are kept in BOARD_FILE and written into every scan row.
BOARDS = [{"id": "A", "t": "A · 1.98 ม.", "x": 650, "y": 1040}, {"id": "B", "t": "B", "x": 1118, "y": 300}]
BOARD_FILE = "signal_survey_boards.json"
STATUSES = ("ok", "slow", "no", "error")
TX_LEVELS = (-12, -9, -6, -3, 0, 3, 6, 9)   # what the ESP32 firmware accepts (SET_POWER)
DOORS = ("closed", "open")
OCCUPANCY = ("empty", "occupied")
PURPOSES = ("calibrate", "validate")
# The points the reduced test plan scans at every TX power (owner 2026-12-03).
KEY_POINTS = ("3", "7", "13", "24", "30", "FL", "BL", "BR", "M", "O1", "O2", "C3", "C6", "C10")
_CODE = re.compile(r"^[A-Za-z0-9_-]{1,8}$")
_ERRORS = ("not_app", "denied", "bluetooth_off", "location_off", "error")
_TEXT = re.compile(r"[^\w .,:/()+\-·]", re.UNICODE)
_ROUND_FILE = re.compile(r"^signal_survey(-[A-Za-z0-9_-]{1,60})?\.jsonl$")
_TZ = timezone(timedelta(hours=7))
_lock = threading.Lock()


def _points():
    cols, rows = [290, 415, 540, 785, 910, 1035], [385, 525, 665, 805, 945]
    out = []
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            side = "ซ้าย" if c < 3 else "ขวา"
            out.append({"id": str(r * 6 + c + 1), "x": x, "y": y, "inside": True,
                        "name": f"ที่นั่ง แถว {r + 1} {side} ตัวที่ {c % 3 + 1}"})
    out += [
        {"id": "F", "x": 660, "y": 245, "inside": True, "name": "หน้าห้อง กลาง (หน้าจอ)"},
        {"id": "FL", "x": 200, "y": 140, "inside": True, "name": "มุมหน้าซ้าย"},
        {"id": "BL", "x": 190, "y": 1010, "inside": True, "name": "มุมหลังซ้าย"},
        {"id": "BR", "x": 1070, "y": 1010, "inside": True, "name": "มุมหลังขวา"},
        {"id": "M", "x": 660, "y": 735, "inside": True, "name": "ทางเดินกลาง"},
        {"id": "O1", "x": 45, "y": 330, "inside": False, "name": "นอกประตูหน้า"},
        {"id": "O2", "x": 45, "y": 900, "inside": False, "name": "นอกประตูหลัง"},
        # Off the plan: measured along the corridor from the front door (x/y None).
        {"id": "C3", "x": None, "y": None, "inside": False, "name": "ทางเดิน ห่างประตูหน้า 3 ม."},
        {"id": "C6", "x": None, "y": None, "inside": False, "name": "ทางเดิน ห่างประตูหน้า 6 ม."},
        {"id": "C10", "x": None, "y": None, "inside": False, "name": "ทางเดิน ห่างประตูหน้า 10 ม."},
    ]
    return out


POINTS = _points()
POINT_IDS = {p["id"] for p in POINTS}
INSIDE = {p["id"]: p["inside"] for p in POINTS}


def _int(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return max(low, min(high, int(value)))


def _text(value, limit):
    """Free text from the page (antenna note, phone model): short, plain characters only."""
    if not isinstance(value, str):
        return ""
    return _TEXT.sub("", value).strip()[:limit]


def _choice(value, allowed):
    return value if value in allowed else None


def status_of(boards, error=None):
    """Green when a board of this room was heard within FAST_MS, amber later, red never."""
    if error:
        return "error"
    times = [b["first_ms"] for b in boards if b["code"].startswith(ROOM) and b["first_ms"] is not None]
    if not times:
        return "no"
    return "ok" if min(times) <= FAST_MS else "slow"


def stats(rssi):
    """Median, min, max, mean, population SD and count of RSSI values (dBm), or None when empty."""
    if not rssi:
        return None
    return {"n": len(rssi), "median": round(statistics.median(rssi), 1), "min": min(rssi), "max": max(rssi),
            "mean": round(statistics.fmean(rssi), 1), "sd": round(statistics.pstdev(rssi), 2)}


def _samples(value, scan_ms):
    """[[ms since the scan started, rssi], ...] from the phone, in time order, capped."""
    out = []
    if not isinstance(value, list):
        return out
    limit = (scan_ms or MAX_SCAN_MS) + 1000
    for s in value[:MAX_SAMPLES]:
        if not isinstance(s, (list, tuple)) or len(s) != 2:
            continue
        t, r = _int(s[0], -1, limit + 1), _int(s[1], -128, 0)
        # out of range is dropped, not clamped: a sample past the scan or a positive RSSI is not real
        if t is None or r is None or not 0 <= t <= limit or not -127 <= r < 0:
            continue
        out.append([t, r])
    out.sort(key=lambda s: s[0])
    return out


def _meta(data):
    """The round's settings sent with each scan (all optional, so v1 pages still work)."""
    tx = data.get("tx_dbm")
    return {"tx_dbm": tx if isinstance(tx, int) and not isinstance(tx, bool) and tx in TX_LEVELS else None,
            "antenna": _text(data.get("antenna"), 60),
            "door": _choice(data.get("door"), DOORS),
            "occupancy": _choice(data.get("occupancy"), OCCUPANCY),
            "purpose": _choice(data.get("purpose"), PURPOSES),
            "phone": _text(data.get("phone"), 60)}


def clean(data):
    """The stored row from the phone's report, or None when it is not one."""
    if not isinstance(data, dict) or data.get("point") not in POINT_IDS:
        return None
    error = data.get("error")
    if error is not None and error not in _ERRORS:
        return None
    scan_ms = _int(data.get("scan_ms"), 0, MAX_SCAN_MS)
    boards = []
    for b in (data.get("boards") or [])[:8] if isinstance(data.get("boards"), list) else []:
        if not isinstance(b, dict) or not isinstance(b.get("code"), str) or not _CODE.match(b["code"]):
            continue
        row = {"code": b["code"], "n": _int(b.get("n"), 0, 100000) or 0,
               "first_ms": _int(b.get("first_ms"), 0, 600000),
               "best": _int(b.get("best"), -127, 20), "avg": _int(b.get("avg"), -127, 20)}
        samples = _samples(b.get("samples"), scan_ms)
        if samples:
            # The server's own numbers from the samples, not the phone's.
            s = stats([r for _, r in samples])
            row.update(samples=samples, stats=s, best=s["max"], avg=round(s["mean"]),
                       first_ms=samples[0][0], codes=_int(b.get("codes"), 0, 1000))
        boards.append(row)
    boards.sort(key=lambda b: b["code"])
    at = datetime.now(_TZ).isoformat(timespec="seconds")
    return {"at": at, "point": data["point"], "inside": INSIDE[data["point"]],
            "status": status_of(boards, error), "error": error,
            "scan_ms": scan_ms, "unfiltered": data.get("unfiltered") is True,
            **_meta(data), "boards": boards}


def path(instance_dir):
    return os.path.join(instance_dir, FILE)


def append(instance_dir, row):
    os.makedirs(instance_dir, exist_ok=True)
    with _lock, open(path(instance_dir), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _plan_xy(x, y):
    """(x, y) when both are whole pixels on the plan, else None (no clamping: a bad tap is refused)."""
    ok = all(isinstance(v, int) and not isinstance(v, bool) for v in (x, y))
    return (x, y) if ok and 0 <= x <= IMAGE_W and 0 <= y <= IMAGE_H else None


def board_positions(instance_dir):
    """BOARDS with the positions the admin set on the page, if any."""
    boards = [dict(b) for b in BOARDS]
    try:
        with open(os.path.join(instance_dir, BOARD_FILE), encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return boards
    for b in boards:
        xy = saved.get(b["id"]) if isinstance(saved, dict) else None
        if isinstance(xy, list) and len(xy) == 2 and _plan_xy(*xy):
            b["x"], b["y"] = xy
    return boards


def move_board(instance_dir, board_id, x, y):
    """Put one board at (x, y) in plan pixels. Returns the boards, or None for a bad request."""
    if board_id not in {b["id"] for b in BOARDS} or not _plan_xy(x, y):
        return None
    with _lock:
        boards = board_positions(instance_dir)
        for b in boards:
            if b["id"] == board_id:
                b["x"], b["y"] = x, y
        os.makedirs(instance_dir, exist_ok=True)
        target = os.path.join(instance_dir, BOARD_FILE)
        with open(target + ".tmp", "w", encoding="utf-8") as f:
            json.dump({b["id"]: [b["x"], b["y"]] for b in boards}, f)
        os.replace(target + ".tmp", target)
    return boards


def board_xy(instance_dir):
    """{board id: [x, y]} stored with each scan, so a round says where the boards were."""
    return {b["id"]: [b["x"], b["y"]] for b in board_positions(instance_dir)}


def deleted(point):
    """A line that takes one point's result off the plan (a wrong tap); earlier lines stay in the file."""
    if point not in POINT_IDS:
        return None
    at = datetime.now(_TZ).isoformat(timespec="seconds")
    return {"at": at, "point": point, "deleted": True}


def _rows(file_path):
    try:
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("point") in POINT_IDS:
                    yield row
    except FileNotFoundError:
        return


def latest(instance_dir):
    """{point id: newest row, with 'tries' = how many times the point was scanned}.
    A 'deleted' line takes the point off until it is scanned again. Samples stay in the
    file; the page gets the statistics only."""
    out, tries = {}, {}
    for row in _rows(path(instance_dir)):
        if row.get("deleted"):
            out.pop(row["point"], None)
            continue
        tries[row["point"]] = tries.get(row["point"], 0) + 1
        row["tries"] = tries[row["point"]]
        for b in row.get("boards") or []:
            b.pop("samples", None)
        out[row["point"]] = row
    return out


def archive(instance_dir):
    """Start a new round: the old file is renamed, never deleted. Returns the new name or None."""
    src = path(instance_dir)
    with _lock:
        if not os.path.exists(src):
            return None
        stamp = datetime.now(_TZ).strftime("%Y%m%d-%H%M%S")
        dst = os.path.join(instance_dir, f"signal_survey-{stamp}.jsonl")
        os.replace(src, dst)
        return os.path.basename(dst)


def rounds(instance_dir):
    """Survey files in the instance folder: the current round first, then the older ones newest first."""
    try:
        names = [n for n in os.listdir(instance_dir) if _ROUND_FILE.match(n)]
    except FileNotFoundError:
        return []
    older = sorted((n for n in names if n != FILE), reverse=True)
    return ([FILE] if FILE in names else []) + older


def _deleted_tries(rows):
    """Indexes of rows taken off the plan by a later 'deleted' line (a wrong tap)."""
    gone, pending = set(), {}
    for i, row in enumerate(rows):
        if row.get("deleted"):
            if row["point"] in pending:
                gone.add(pending.pop(row["point"]))
        else:
            pending[row["point"]] = i
    return gone


SUMMARY_FIELDS = ["round", "at", "room", "point", "inside", "purpose", "tx_dbm", "antenna", "door",
                  "occupancy", "phone", "scan_ms", "status", "error", "unfiltered", "board",
                  "first_ms", "n", "median", "mean", "sd", "min", "max", "codes", "has_samples"]
SAMPLE_FIELDS = ["round", "at", "point", "inside", "purpose", "tx_dbm", "door", "occupancy", "phone",
                 "board", "t_ms", "rssi"]


def export_csv(instance_dir, names, samples=False):
    """CSV text: one row per board per scan (or per RSSI sample with samples=True).
    A scan that heard no board gives one summary row with an empty board.
    Tries a later 'deleted' line took off the plan are left out."""
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=SAMPLE_FIELDS if samples else SUMMARY_FIELDS, extrasaction="ignore")
    w.writeheader()
    for name in names:
        rows = list(_rows(os.path.join(instance_dir, name)))
        gone = _deleted_tries(rows)
        for i, row in enumerate(rows):
            if row.get("deleted") or i in gone:
                continue
            base = {"round": name, "at": row.get("at"), "room": ROOM, "point": row["point"],
                    "inside": int(row.get("inside", INSIDE[row["point"]])),
                    "purpose": row.get("purpose") or "", "tx_dbm": "" if row.get("tx_dbm") is None else row["tx_dbm"],
                    "antenna": row.get("antenna") or "", "door": row.get("door") or "",
                    "occupancy": row.get("occupancy") or "", "phone": row.get("phone") or "",
                    "scan_ms": row.get("scan_ms") or "", "status": row.get("status"),
                    "error": row.get("error") or "", "unfiltered": int(bool(row.get("unfiltered")))}
            boards = row.get("boards") or []
            if samples:
                for b in boards:
                    for t, r in b.get("samples") or []:
                        w.writerow({**base, "board": b["code"], "t_ms": t, "rssi": r})
                continue
            if not boards:
                w.writerow({**base, "board": "", "n": 0, "has_samples": 0})
            for b in boards:
                s = b.get("stats") or {}
                w.writerow({**base, "board": b["code"], "first_ms": b.get("first_ms"), "n": s.get("n", b.get("n")),
                            "median": s.get("median", ""), "mean": s.get("mean", b.get("avg")),
                            "sd": s.get("sd", ""), "min": s.get("min", ""), "max": s.get("max", b.get("best")),
                            "codes": "" if b.get("codes") is None else b["codes"],
                            "has_samples": int(bool(b.get("samples")))})
    return out.getvalue()
