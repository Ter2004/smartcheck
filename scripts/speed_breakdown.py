"""Where a check-in's time went, per attempt, from the server log.

Joins each attempt's [CLIENT] line (sent with the check-in) and [CLIENT_RESULT] line
(sent after the answer) by client_rid and prints the phone's marks as a timeline from
"screen ready", then the step durations. Read-only; nothing is sent anywhere.

    venv/Scripts/python.exe scripts/speed_breakdown.py                 # today's attempts
    venv/Scripts/python.exe scripts/speed_breakdown.py 2026-11-21      # one day
    venv/Scripts/python.exe scripts/speed_breakdown.py 2026-11-21 other.log

Marks are ms on the phone's page clock (0 = the tap that opened the page). See
_RESULT_MARKS in app/routes/api_checkin.py for what each one means.
"""
import re
import sys
from datetime import date
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "server-console.log"
PAIR = re.compile(r"(\w+)=(\S+)")
# Durations in the [CLIENT_RESULT] line, not points in time.
DURATIONS = {"round_trip", "server", "upload_est", "body_bytes", "mesh_init_block", "mesh_init_longest",
             "mesh_warm_block"}


def numbers(text):
    """key=value pairs of a log line; '123ms' -> 123, 'None' dropped."""
    out = {}
    for key, value in PAIR.findall(text):
        value = value[:-2] if value.endswith("ms") else value
        if value != "None":
            out[key] = int(value) if value.lstrip("-").isdigit() else value
    return out


def read(path, day):
    attempts = {}
    with open(path, encoding="utf-8", errors="replace") as log:
        for line in log:
            if not line.startswith(day) or ("[CLIENT]" not in line and "[CLIENT_RESULT]" not in line):
                continue
            kind = "result" if "[CLIENT_RESULT]" in line else "client"
            fields = numbers(line.split("[CLIENT_RESULT]" if kind == "result" else "[CLIENT]", 1)[1])
            rid = fields.get("client_rid")
            if rid:
                attempts.setdefault(rid, {"time": line[11:19]})[kind] = fields
    return attempts


def span(marks, start, end):
    return marks[end] - marks[start] if start in marks and end in marks else None


def show(rid, attempt):
    client, result = attempt.get("client", {}), attempt.get("result", {})
    marks = {k: v for k, v in result.items() if isinstance(v, int) and k not in DURATIONS
             and k not in ("cold", "ready")}
    print(f"{attempt['time']}  {rid[:8]}  {result.get('outcome', '?')}  "
          f"page ready -> recorded {result.get('ready', '?')} ms (from the tap: {result.get('cold', '?')} ms)")
    zero = marks.get("screen_ready", 0)
    for name, at in sorted(marks.items(), key=lambda item: item[1]):
        print(f"    {at - zero:+6d}  {name}")
    steps = [
        ("scan", span(marks, "ble_scan_start", "ble_token_found")),
        ("  plugin start", span(marks, "ble_scan_start", "ble_scan_asked")),
        ("  radio (asked -> board heard)", span(marks, "ble_scan_asked", "ble_board_heard")),
        ("  plugin stop", span(marks, "ble_board_heard", "ble_token_found")),
        ("board -> face model start", span(marks, "ble_token_found", "mesh_init_start")),
        ("face model initialize()", span(marks, "mesh_init_start", "mesh_init_done")),
        ("  of which page blocked", result.get("mesh_init_block")),
        ("  longest single block", result.get("mesh_init_longest")),
        ("face model first frame (graph)", span(marks, "mesh_init_done", "mesh_warm_done")),
        ("  of which page blocked", result.get("mesh_warm_block")),
        ("board -> camera ready", span(marks, "ble_token_found", "camera_ready")),
        ("board -> first camera frame answered", span(marks, "ble_token_found", "first_frame")),
        ("board -> first face", span(marks, "ble_token_found", "first_face")),
        ("first face -> captured (hold still)", span(marks, "first_face", "capture_complete")),
        ("upload + server", result.get("round_trip")),
        ("  server", result.get("server")),
    ]
    print("    " + " | ".join(f"{name.strip()} {value}" for name, value in steps if value is not None))
    extra = {k: client.get(k) for k in ("first", "lag", "results", "unfiltered", "prescan", "frames", "resets") if k in client}
    if extra:
        print("    scan report:", ", ".join(f"{k}={v}" for k, v in extra.items()))
    print()


def main():
    day = sys.argv[1] if len(sys.argv) > 1 else date.today().isoformat()
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else LOG
    attempts = read(path, day)
    if not attempts:
        print(f"no [CLIENT]/[CLIENT_RESULT] lines for {day} in {path}")
    for rid, attempt in attempts.items():
        show(rid, attempt)


if __name__ == "__main__":
    main()
