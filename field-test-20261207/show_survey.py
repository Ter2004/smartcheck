"""Print the signal-survey scans taken on test day (default 2026-12-07), read-only.
Run from the smartcheck_project folder:  python field-test-20261207/show_survey.py [YYYY-MM-DD] [--seats] [--by-point]   (--seats = seat points 1-30 only)"""
import glob, json, sys
sys.stdout.reconfigure(encoding="utf-8")

args = [a for a in sys.argv[1:] if not a.startswith("--")]
by_point = "--by-point" in sys.argv
seats_only = "--seats" in sys.argv
day = args[0] if args else "2026-12-07"
seen, rows = set(), []
for path in glob.glob("instance/signal_survey*.jsonl"):
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        key = (r.get("at"), r.get("point"))
        if str(r.get("at", "")).startswith(day) and key not in seen and r.get("status") != "deleted" \
                and (not seats_only or str(r.get("point")).isdigit()):
            seen.add(key)
            rows.append(r)
ORDER = [str(i) for i in range(1, 31)] + ["F", "FL", "BL", "BR", "M", "O1", "O2", "C3", "C6", "C10"]
rank = {p: i for i, p in enumerate(ORDER)}
rows.sort(key=(lambda r: (rank.get(str(r["point"]), 99), r["at"])) if by_point else (lambda r: r["at"]))
print(f"{'time':8} {'point':5} {'board':6} {'n':>4} {'median':>6} {'min':>5} {'max':>5}  tx  door   antenna / phone")
for r in rows:
    t = r["at"][11:19]
    meta = f"{r.get('tx_dbm', '')!s:>3} {r.get('door', ''):6} {r.get('antenna', '')} / {r.get('phone', '')}"
    for b in r.get("boards") or [{"code": "-", "n": 0}]:
        s = b.get("stats") or {}
        print(f"{t:8} {r['point']:5} {b['code']:6} {b.get('n', 0):>4} {s.get('median', b.get('avg', '')):>6} "
              f"{s.get('min', ''):>5} {s.get('max', ''):>5}  {meta}")
print(f"\n{len(rows)} scans on {day}")
