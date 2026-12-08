"""Draw the A0 poster's data figures from the 7 Dec 2026 classroom test and write them into
poster/poster.html between <!-- FIG:name --> and <!-- /FIG:name --> markers.

    venv\\Scripts\\python.exe poster\\tools\\make_figures.py

Standard library only. Inputs (all in the repository or the instance folder):
- field-test-20261207/test1-server-console.log      seat rounds 15:19-15:25:48
- field-test-20261207/test2-outside-C6-O1-O2-...log outside points, by the owner's times:
      C6 15:27:40-15:28:40, O1 15:28:40-15:29:40, O2 15:29:45-15:30:20
- field-test-20261207/test3-face-swap-...log        face swap 15:31-15:37
- instance/signal_survey.jsonl                      evening survey after re-mounting board A
The numbers it prints are the ones quoted in the poster text (see README.md).
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POSTER = ROOT / "poster" / "poster.html"
LOGS = ROOT / "field-test-20261207"
SURVEY = ROOT / "instance" / "signal_survey.jsonl"
REPEAT = "15:20:18"   # a student checked in a second time in round 1 (test-repeat mode): not counted

BLUE, DEEP, LT, LT2, LINE = "#2D64D2", "#1F4693", "#EEF3FB", "#B3C7EF", "#E2E4E9"
INK, INK2, MUTED, ORANGE, OK = "#121212", "#3A404A", "#656E81", "#EB6834", "#1F6B3F"
FONT = "font-family=\"IBM Plex Sans, sans-serif\""


# ---------------------------------------------------------------- read the logs
def read_attempts():
    """One dict per server check-in attempt (and per check-in stopped on the phone as 'outside')."""
    req, timing = {}, {}
    for name in ("test1-server-console.log", "test2-outside-C6-O1-O2-server-console.log",
                 "test3-face-swap-server-console.log"):
        for line in open(LOGS / name, encoding="utf-8", errors="replace"):
            m = re.match(r"^2026-12-07T(\d\d:\d\d:\d\d)", line)
            if not m or m.group(1) < "15:19:00":
                continue
            ts = m.group(1)
            if "[CLIENT_RESULT]" in line:
                kv = dict(p.split("=", 1) for p in line.split("[CLIENT_RESULT]", 1)[1].split() if "=" in p)
                timing[kv.get("client_rid")] = (ts, kv)
                continue
            if "[SCAN_LOG]" in line and "source=checkin result=outside" in line:
                g = re.search(r"'6601A': \{[^}]*'median': (-?[\d.]+)", line)
                req["phone-" + ts] = dict(t=ts, A=float(g.group(1)) if g else None, phone_stop=True)
                continue
            rid = re.search(r"request_id=(\w+)", line)
            if not rid or "api_checkin.checkin " not in line + " ":
                continue
            r = req.setdefault(rid.group(1), {})
            if "[CLIENT]" in line:
                r["t"] = ts
                r["crid"] = re.search(r"client_rid=([\w-]+)", line).group(1)
            elif "[RSSI]" in line:
                d = json.loads(re.search(r"detail=(\{.*\})", line).group(1))["boards"].get("6601A") or {}
                r["A"] = d.get("median")
            elif "[RSSI_GATE]" in line:
                r["gate"] = re.search(r"state=(\w+)", line).group(1)
            elif "[FACE]" in line:
                g = re.search(r"best=([\d.]+).*pass=(\w+)", line)
                r["face"] = float(g.group(1))
            elif "[REQ]" in line:
                r["ok"] = " status=200" in line
    out = []
    for r in req.values():
        if "t" not in r:
            continue
        kv = timing.get(r.get("crid"), (None, {}))
        r["timing"], r["result_ts"] = kv[1], kv[0]
        out.append(r)
    return sorted(out, key=lambda r: r["t"])


def window(t):
    if "15:19:00" <= t <= "15:25:48":
        return "seat"
    if "15:27:40" <= t <= "15:28:40":
        return "C6"
    if "15:28:40" < t <= "15:29:40":
        return "O1"
    if "15:29:45" <= t <= "15:30:20":
        return "O2"
    if "15:31:00" <= t <= "15:37:00":
        return "swap"
    return None


def num(kv, k):
    v = kv.get(k, "None").rstrip("ms")
    return int(v) if v.isdigit() else None


# ---------------------------------------------------------------- figures
def fmt(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def strip_plot(rows, lo, hi, ticks, unit, marks, width=1000, label_w=250, row_h=86, title_x=""):
    """rows: [(label, sub, [(value, filled)])]; marks: [(value, text, colour, dashed)]."""
    top, bottom = 50, 70
    h = top + row_h * len(rows) + bottom
    x = lambda v: label_w + (v - lo) / (hi - lo) * (width - label_w - 20)
    s = [f'<svg viewBox="0 0 {width} {h}" width="100%" {FONT} role="img">']
    for v, text, colour, dashed, *band in marks:
        if band:
            s.append(f'<rect x="{x(band[0]):.1f}" y="{top - 10}" width="{x(v) - x(band[0]):.1f}" '
                     f'height="{row_h * len(rows) + 10}" fill="{colour}" opacity="0.13"/>')
            continue
        dash = ' stroke-dasharray="9 7"' if dashed else ""
        s.append(f'<line x1="{x(v):.1f}" y1="{top - 12}" x2="{x(v):.1f}" y2="{top + row_h * len(rows)}" '
                 f'stroke="{colour}" stroke-width="3"{dash}/>')
        anchor, dx = ("end", -8) if dashed else ("start", 8)
        s.append(f'<text x="{x(v) + dx:.1f}" y="{top - 20}" text-anchor="{anchor}" font-size="22" font-weight="700" fill="{colour}">{text}</text>')
    for i, (label, sub, pts) in enumerate(rows):
        cy = top + row_h * i + row_h / 2
        s.append(f'<line x1="{label_w}" y1="{cy}" x2="{width - 20}" y2="{cy}" stroke="{LINE}" stroke-width="2"/>')
        s.append(f'<text x="{label_w - 18}" y="{cy - 4}" text-anchor="end" font-size="25" font-weight="700" fill="{INK}">{label}</text>')
        s.append(f'<text x="{label_w - 18}" y="{cy + 24}" text-anchor="end" font-size="20" fill="{MUTED}">{sub}</text>')
        seen = {}
        for v, filled, *colour in sorted(pts):
            k = round(v * 2) / 2
            seen[k] = seen.get(k, 0) + 1
            dy = ((seen[k] - 1) % 4) * 13 * (1 if seen[k] % 2 else -1) * 0.9
            c = colour[0] if colour else BLUE
            s.append(f'<circle cx="{x(v):.1f}" cy="{cy + dy:.1f}" r="10" fill="{c if filled else "#fff"}" '
                     f'stroke="{c}" stroke-width="3.5" opacity="0.92"/>')
    for v in ticks:
        s.append(f'<line x1="{x(v):.1f}" y1="{top + row_h * len(rows)}" x2="{x(v):.1f}" y2="{top + row_h * len(rows) + 8}" stroke="{MUTED}" stroke-width="2"/>')
        s.append(f'<text x="{x(v):.1f}" y="{top + row_h * len(rows) + 34}" text-anchor="middle" font-size="22" fill="{MUTED}">{fmt(v)}</text>')
    s.append(f'<text x="{(label_w + width) / 2:.0f}" y="{h - 4}" text-anchor="middle" font-size="22" fill="{INK2}">{unit}</text>')
    s.append("</svg>")
    return "\n".join(s)


def stage_bar(stages, total):
    """Horizontal stacked bar of mean stage times (s)."""
    width, x0, scale = 1000, 24, 960 / 8.0
    colours = ["#1F4693", "#2D64D2", "#5F8BE0", "#9DB7EC", ORANGE]
    s = [f'<svg viewBox="0 0 {width} 250" width="100%" {FONT} role="img">']
    x = x0
    for i, (name, sub, v) in enumerate(stages):
        w = v * scale
        s.append(f'<rect x="{x:.1f}" y="40" width="{w:.1f}" height="70" fill="{colours[i]}"/>')
        s.append(f'<text x="{x + w / 2:.1f}" y="84" text-anchor="middle" font-size="24" font-weight="700" fill="{"#fff" if i < 3 or i == 4 else INK}">{v:.1f}</text>')
        ly = 150 if i % 2 == 0 else 205
        s.append(f'<line x1="{x + w / 2:.1f}" y1="112" x2="{x + w / 2:.1f}" y2="{ly - 24}" stroke="{MUTED}" stroke-width="1.5"/>')
        anchor = "start" if i == 0 else "end" if i == len(stages) - 1 else "middle"
        s.append(f'<text x="{x + w / 2 + (-8 if i == 0 else 0):.1f}" y="{ly}" text-anchor="{anchor}" font-size="21" font-weight="600" fill="{INK}">{name}</text>')
        s.append(f'<text x="{x + w / 2 + (-8 if i == 0 else 0):.1f}" y="{ly + 24}" text-anchor="{anchor}" font-size="18" fill="{MUTED}">{sub}</text>')
        x += w
    for t in range(0, 9):
        s.append(f'<text x="{x0 + t * scale:.1f}" y="28" text-anchor="middle" font-size="19" fill="{MUTED}">{t} s</text>')
    s.append(f'<line x1="{x:.1f}" y1="34" x2="{x:.1f}" y2="116" stroke="{INK}" stroke-width="3"/>')
    s.append("</svg>")
    return "\n".join(s)


def room_plan(survey, test_seats):
    """Schematic of COC401 in the survey page's plan coordinates (room-6601.jpg, 1322 x 1190 px)."""
    px_m = (1188 - 135) / 7.95                           # the plan's 7.95 m dimension line
    vb = (-215, 20, 1500, 1150)
    s = [f'<svg viewBox="{" ".join(map(str, vb))}" width="100%" {FONT} role="img" '
         f'aria-label="Floor plan of room COC401 with board positions and the signal measured at each point">']
    # corridor along the door wall
    s.append(f'<rect x="-205" y="40" width="315" height="1110" fill="#F1F2F4"/>')
    s.append(f'<text transform="translate(-160 980) rotate(-90)" font-size="30" font-weight="600" fill="{MUTED}" letter-spacing="3">CORRIDOR</text>')
    # room
    s.append(f'<rect x="128" y="72" width="1035" height="980" fill="#FBFBFA" stroke="{INK}" stroke-width="16"/>')
    for y0, y1, name in ((170, 292, "front door"), (940, 1002, "back door")):
        s.append(f'<rect x="114" y="{y0}" width="28" height="{y1 - y0}" fill="#FBFBFA"/>')
        s.append(f'<path d="M128 {y0} A {y1 - y0} {y1 - y0} 0 0 0 {128 - (y1 - y0) * 0.72:.0f} {y0 + (y1 - y0) * 0.7:.0f}" '
                 f'fill="none" stroke="{MUTED}" stroke-width="3" stroke-dasharray="7 6"/>')
        s.append(f'<text x="98" y="{(y0 + y1) / 2 + 9 if y0 < 500 else y1 + 2:.0f}" text-anchor="end" font-size="23" fill="{INK2}">{name}</text>')
    s.append(f'<line x1="1163" y1="150" x2="1163" y2="1000" stroke="#8FB3E8" stroke-width="16"/>')
    s.append(f'<text transform="translate(1205 470) rotate(90)" font-size="24" fill="{MUTED}">windows</text>')
    s.append(f'<rect x="510" y="96" width="300" height="18" rx="4" fill="{INK2}"/>')
    s.append(f'<text x="660" y="146" text-anchor="middle" font-size="24" fill="{INK2}">screen (front of room)</text>')
    for y0 in (305, 445, 585, 725, 865):
        for x0 in (220, 713):
            s.append(f'<rect x="{x0}" y="{y0}" width="387" height="60" rx="6" fill="#E6E9EF"/>')
    # every seat, measured or not
    cols, rows = [290, 415, 540, 785, 910, 1035], [385, 525, 665, 805, 945]
    seats = {str(r * 6 + c + 1): (x, y) for r, y in enumerate(rows) for c, x in enumerate(cols)}
    standing = {"F": (660, 245), "FL": (200, 140), "BL": (190, 1010), "BR": (1070, 1010),
                "O1": (45, 330), "O2": (45, 900)}
    for sid, (x, y) in seats.items():
        if sid not in survey:
            s.append(f'<circle cx="{x}" cy="{y}" r="17" fill="#fff" stroke="#C4C9D2" stroke-width="3"/>')
            s.append(f'<text x="{x}" y="{y + 7}" text-anchor="middle" font-size="18" fill="{MUTED}">{sid}</text>')

    def colour(v):
        if v >= -65:
            return DEEP, "#fff"
        if v >= -70:
            return BLUE, "#fff"
        if v >= -74:
            return LT2, INK
        return ORANGE, "#fff"

    for pid, v in survey.items():
        x, y = seats.get(pid) or standing[pid]
        fill, text = colour(v)
        square = pid not in seats
        if pid in test_seats:
            s.append(f'<circle cx="{x}" cy="{y}" r="49" fill="none" stroke="{OK}" stroke-width="6"/>')
        if square:
            s.append(f'<rect x="{x - 40}" y="{y - 40}" width="80" height="80" rx="10" fill="{fill}"/>')
        else:
            s.append(f'<circle cx="{x}" cy="{y}" r="40" fill="{fill}"/>')
        s.append(f'<text x="{x}" y="{y + 9}" text-anchor="middle" font-size="{27 if v == int(v) else 23}" font-weight="700" fill="{text}">{fmt(v)}</text>')
        lx, anchor = (x + 50, "start") if pid == "FL" else (x, "middle")
        ly = y + 8 if pid == "FL" else y - 50 if pid not in ("BL", "BR", "O2") else y + 72
        if pid in ("O1", "O2"):
            ly = y - 52
        s.append(f'<text x="{lx}" y="{ly}" text-anchor="{anchor}" font-size="22" font-weight="700" fill="{INK2}">{pid}</text>')
    # boards
    for x, y, name, sub in ((650, 1040, "A", "back wall, 1.98 m"), (1118, 300, "B", "window wall")):
        s.append(f'<rect x="{x - 26}" y="{y - 26}" width="52" height="52" rx="8" fill="{ORANGE}" stroke="#fff" stroke-width="4"/>')
        s.append(f'<text x="{x}" y="{y + 10}" text-anchor="middle" font-size="28" font-weight="700" fill="#fff">{name}</text>')
    s.append(f'<text x="650" y="1100" text-anchor="middle" font-size="24" font-weight="600" fill="{INK}">board A (measured): back wall, 1.98 m high</text>')
    s.append(f'<text x="1100" y="252" text-anchor="end" font-size="22" fill="{INK2}">board B (no cut-off)</text>')
    # scale bar and the room size
    s.append(f'<line x1="880" y1="1128" x2="{880 + 2 * px_m:.0f}" y2="1128" stroke="{INK}" stroke-width="6"/>')
    s.append(f'<text x="{880 + px_m:.0f}" y="1160" text-anchor="middle" font-size="22" fill="{INK2}">2 m</text>')
    s.append(f'<text x="128" y="58" font-size="24" fill="{INK2}">7.95 m wide · 8.97 m deep · 2.57 m high · 30 seats</text>')
    s.append("</svg>")
    return "\n".join(s)


def write_fig(html, name, svg):
    a, b = f"<!-- FIG:{name} -->", f"<!-- /FIG:{name} -->"
    i, j = html.index(a) + len(a), html.index(b)
    return html[:i] + "\n" + svg + "\n" + html[j:]


def figures(verbose=True):
    """Every data figure as SVG text, plus the survey values: {name: svg, 'survey': {...}}."""
    out_print = print if verbose else (lambda *a, **k: None)
    attempts = read_attempts()
    # seat check-ins: stages and totals
    seats = [r for r in attempts if window(r["t"]) == "seat" and r.get("ok") and r["t"] != REPEAT]
    keys = [("ble_scan_start", "ble_token_found"), ("ble_token_found", "first_face"),
            ("first_face", "capture_complete"), ("capture_complete", "upload_start"),
            ("upload_start", "attendance_result")]
    stages = [[(num(r["timing"], b) - num(r["timing"], a)) / 1000 for r in seats] for a, b in keys]
    totals = [(num(r["timing"], "attendance_result") - num(r["timing"], "ble_scan_start")) / 1000 for r in seats]
    server = [num(r["timing"], "server") / 1000 for r in seats]
    out_print(f"seat check-ins n={len(seats)} mean={st.mean(totals):.2f} median={st.median(totals):.2f} "
          f"min={min(totals)} max={max(totals)}; server mean {st.mean(server):.2f}")
    means = [st.mean(v) for v in stages]
    out_print("stage means", [round(m, 2) for m in means], "sum", round(sum(means), 2))
    names = [("find board", "BLE"), ("camera to face", "camera start"), ("steady capture", "face held still"),
             ("encode + signal", "photos, RSSI report"), ("send + server", f"server {st.mean(server):.1f} s")]
    bar = stage_bar([(n, sub, m) for (n, sub), m in zip(names, means)], st.mean(totals))

    # signal at each place, real check-ins
    def pts(win):
        rows = [r for r in attempts if window(r["t"]) == win and r.get("A") is not None and r["t"] != REPEAT]
        return [(r["A"], bool(r.get("ok"))) for r in rows]
    groups = {w: pts(w) for w in ("seat", "O2", "O1", "C6")}
    for w, v in groups.items():
        out_print(w, "attempts", len(v), "accepted", sum(ok for _, ok in v))
    rssi = strip_plot(
        [("Seats", f"{sum(o for _, o in groups['seat'])} of {len(groups['seat'])} accepted", groups["seat"]),
         ("Back door O2", f"{sum(o for _, o in groups['O2'])} of {len(groups['O2'])} accepted", groups["O2"]),
         ("Front door O1", f"{sum(o for _, o in groups['O1'])} of {len(groups['O1'])} accepted", groups["O1"]),
         ("Corridor C6", f"{sum(o for _, o in groups['C6'])} of {len(groups['C6'])} accepted", groups["C6"])],
        -92, -54, [-90, -85, -80, -75, -70, -65, -60, -55], "median RSSI of board A in the check-in (dBm)",
        [(-77, "", ORANGE, False, -83), (-77, "cut −77", ORANGE, False), (-83, "outside below −83", MUTED, True)])

    # face scores
    gen = [r["face"] for r in attempts if r.get("ok") and r.get("face") is not None
           and window(r["t"]) in ("seat", "O1", "O2") and r["t"] != REPEAT]
    imp = [r["face"] for r in attempts if window(r["t"]) == "swap" and r.get("face") is not None and not r.get("ok")]
    out_print("genuine", len(gen), min(gen), max(gen), "impostor", len(imp), min(imp), max(imp))
    face = strip_plot([("Own face", f"{len(gen)} accepted", [(v, True) for v in gen]),
                       ("Another person", f"{len(imp)} rejected", [(v, False, ORANGE) for v in imp])],
                      0, 1, [0, 0.2, 0.4, 0.6, 0.8, 1.0], "best cosine similarity to the account's 7 templates (ArcFace)",
                      [(0.40, "threshold 0.40", INK, True)], row_h=100)

    # rounds: whole-round time, first scan start to last record
    out_print("rounds (first start -> last record, s):")
    for a, b in (("15:19:00", "15:21:30"), ("15:22:00", "15:22:45"), ("15:23:00", "15:23:45"),
                 ("15:24:00", "15:24:45"), ("15:24:50", "15:25:48")):
        rs = [r for r in seats if a <= r["t"] <= b]
        def sec(t):
            h, m, s_ = map(int, t.split(":"))
            return h * 3600 + m * 60 + s_
        ends = [sec(r["result_ts"]) for r in rs]
        starts = [sec(r["result_ts"]) - (num(r["timing"], "attendance_result") - num(r["timing"], "ble_scan_start")) / 1000 for r in rs]
        tt = [(num(r["timing"], "attendance_result") - num(r["timing"], "ble_scan_start")) / 1000 for r in rs]
        out_print(f"  {a}: n={len(rs)} mean={st.mean(tt):.1f} max={max(tt)} round={max(ends) - min(starts):.1f}")

    # survey after re-mounting board A (CPH2339, doors closed, newest row per point)
    survey = {}
    for line in open(SURVEY, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if not (r.get("phone") or "").startswith("CPH2339") or r.get("door") != "closed":
            continue
        a = [b for b in r.get("boards") or [] if b.get("code") == "6601A" and b.get("samples")]
        if a:
            survey[r["point"]] = st.median(x[1] for x in a[0]["samples"])
    out_print("survey", survey)
    plan = room_plan({k: v for k, v in survey.items() if not k.startswith("C")}, {"1", "3", "13", "24", "30"})

    return {"plan": plan, "stages": bar, "rssi": rssi, "face": face, "survey": survey}


def main():
    figs = figures()
    html = POSTER.read_text(encoding="utf-8")
    for name in ("plan", "stages", "rssi", "face"):
        html = write_fig(html, name, figs[name])
    POSTER.write_text(html, encoding="utf-8")
    print("figures written into", POSTER)


if __name__ == "__main__":
    sys.exit(main())
