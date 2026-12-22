"""Build field_test_t1/t2/t3 SQL from the saved 2026-12-07 server logs."""
import re
from pathlib import Path
HERE = Path(__file__).parent
SETS = [("field_test_t1", "test1-server-console.log", "T1 seats"),
        ("field_test_t2", "test2-outside-C6-O1-O2-server-console.log", "T2 outside"),
        ("field_test_t3", "test3-face-swap-server-console.log", "T3 face swap")]
def kv(l, k):
    m = re.search(k + r"=([^\s]+)", l); return m.group(1) if m else None
def num(v):
    try: return str(float(v))
    except (TypeError, ValueError): return "null"
def s(v): return "null" if v in (None, "None", "") else "'" + v.replace("'", "''") + "'"
out = ["-- Field test 2026-12-07, COC401, 5 students. Source: server logs in field-test-20261207/.",
       "-- Each row = one check-in attempt seen by the server.", "begin;"]
for table, f, label in SETS:
    rows = {}
    for l in (HERE / f).read_text(encoding="utf-8", errors="replace").splitlines():
        if "endpoint=api_checkin.checkin " not in l: continue
        rid = kv(l, "request_id")
        if not rid: continue
        r = rows.setdefault(rid, {"t": l[:19]})
        if "[REQ]" in l: r["status"], r["ms"] = kv(l, "status"), kv(l, "total").rstrip("ms")
        elif "[RSSI_GATE]" in l: r["room"], r["board"], r["rssi"], r["cut"] = kv(l,"state"), kv(l,"board"), kv(l,"rssi"), kv(l,"cut")
        elif "[FACE]" in l: r["face"] = kv(l, "best")
        elif "[COMBINED_SPOOF]" in l: r["photo"] = kv(l, "decision")
    rows = sorted((r for r in rows.values() if "status" in r), key=lambda r: r["t"])
    out += [f"create table if not exists public.{table} (",
            "  attempt int primary key,", "  checked_at timestamptz not null,",
            "  result text not null,          -- PASS / REJECT", "  http_status int,",
            "  room_check text,               -- inside / uncertain / outside / few",
            "  board text,", "  rssi_dbm numeric,", "  rssi_cut numeric,",
            "  face_score numeric,            -- match needs >= 0.40", "  photo_check text,               -- real / spoof",
            "  server_ms numeric", ");",
            f"alter table public.{table} enable row level security;",
            f"comment on table public.{table} is '{label}, field test 2026-12-07 COC401 (from server logs)';",
            f"truncate public.{table};",
            f"insert into public.{table} values"]
    vals = []
    for i, r in enumerate(rows, 1):
        vals.append(f"  ({i}, '{r['t']}+07', '{'PASS' if r['status']=='200' else 'REJECT'}', {r['status']}, "
                    f"{s(r.get('room'))}, {s(r.get('board'))}, {num(r.get('rssi'))}, {num(r.get('cut'))}, "
                    f"{num(r.get('face'))}, {s(r.get('photo'))}, {num(r.get('ms'))})")
    out.append(",\n".join(vals) + ";")
out.append("commit;")
(HERE / "field_test_tables.sql").write_text("\n".join(out) + "\n", encoding="utf-8")
print("ok")
