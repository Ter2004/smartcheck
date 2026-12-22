"""Show every check-in attempt from the 2026-12-07 five-person test (T1-T3).

Run:  python show_results.py
Reads the three saved server logs in this folder. Prints one row per attempt.
"""
import re
from pathlib import Path

HERE = Path(__file__).parent
FILES = [
    ("T1 seats", "test1-server-console.log"),
    ("T2 outside", "test2-outside-C6-O1-O2-server-console.log"),
    ("T3 face swap", "test3-face-swap-server-console.log"),
]
RID = re.compile(r"request_id=(\w+)")


def kv(line, key):
    m = re.search(key + r"=([^\s]+)", line)
    return m.group(1) if m else ""


for test, name in FILES:
    rows = {}
    for line in (HERE / name).read_text(encoding="utf-8", errors="replace").splitlines():
        if "endpoint=api_checkin.checkin " not in line:
            continue
        m = RID.search(line)
        if not m:
            continue
        r = rows.setdefault(m.group(1), {"time": line[11:19]})
        if "[REQ]" in line:
            r["status"] = kv(line, "status")
            r["ms"] = kv(line, "total")
        elif "[RSSI_GATE]" in line:
            r["room"] = kv(line, "state")
            r["rssi"] = kv(line, "rssi")
        elif "[FACE]" in line:
            r["face"] = kv(line, "best")
        elif "[COMBINED_SPOOF]" in line:
            r["spoof"] = kv(line, "decision")
    rows = [r for r in rows.values() if "status" in r]
    ok = sum(r["status"] == "200" for r in rows)
    print(f"\n=== {test}: {ok} passed / {len(rows)} attempts ===")
    print(f"{'time':8}  {'result':7}  {'room':9}  {'rssi':6}  {'face':6}  {'photo':6}  server")
    for r in sorted(rows, key=lambda x: x["time"]):
        res = "PASS" if r["status"] == "200" else "REJECT"
        print(f"{r['time']:8}  {res:7}  {r.get('room',''):9}  {r.get('rssi',''):6}  "
              f"{r.get('face',''):6}  {r.get('spoof',''):6}  {r.get('ms','')}")
