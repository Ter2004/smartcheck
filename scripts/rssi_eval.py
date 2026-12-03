"""Inside/outside separation from signal-survey CSVs (Phase 25, 2026-12-03; Phase 27a).

Reads the CSVs from /admin/signal-survey/export.csv and reports, from measured data
only, how well RSSI separates points inside room 6601 from points outside it:

  * filters (samples CSV only): median, moving average of the last K samples and an
    exponential moving average, each over a window of W seconds;
  * each scan is cut into non-overlapping W-second windows (--per-scan all, the default),
    so a 30 s scan gives 10 three-second tries; --per-scan first keeps only the first;
  * ways to combine the two boards: strongest, average, dual threshold, weighted;
  * thresholds chosen on the "calibrate" scans and then checked on the "validate" scans:
    TAR, FAR, FRR (with a 95% upper bound), separation margin, time to first board;
  * a three-level policy (VERIFIED >= v > FLAG >= f > RETRY) and a per-point table.

Windows of one scan are not independent tries (same place, same minute), so the upper
bounds are optimistic; the per-point table shows which places fail.

Nothing here changes a check-in. Fingerprinting is not attempted: it needs far more
labelled outside points than a survey round collects (it is reported as such).

Usage:
  python scripts/rssi_eval.py --summary all.csv [--samples all-samples.csv]
         [--room 6601] [--windows 3,5,8] [--by tx_dbm,door,antenna]
         [--per-scan all|first] [--policy -65,-70]
"""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict

FLOOR = -100          # value for a board not heard in a scan (average / weighted methods)
MA_K = 10             # moving average: last K samples
EMA_ALPHA = 0.3       # exponential moving average weight of the newest sample
THRESHOLDS = range(-100, -29)


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(summary_paths, sample_paths, room):
    """{scan key: scan} from summary rows, with per-board samples when given.
    Identical scans in two files (a copied round) are counted once."""
    scans = {}
    for path in summary_paths:
        for r in read_csv(path):
            key = (r["at"], r["point"])            # the same scan in two files has the same time and point
            if key in scans and scans[key]["round"] != r["round"]:
                continue                           # a copy of a round already read
            s = scans.setdefault(key, {
                "round": r["round"],
                "point": r["point"], "inside": r["inside"] == "1", "purpose": r.get("purpose") or "",
                "tx_dbm": r.get("tx_dbm") or "", "door": r.get("door") or "", "phone": r.get("phone") or "",
                "antenna": r.get("antenna") or "", "scan_ms": _num(r.get("scan_ms")),
                "status": r.get("status"), "error": r.get("error") or "", "boards": {}})
            if r.get("board", "").startswith(room):
                s["boards"][r["board"]] = {"median": _num(r.get("median")), "mean": _num(r.get("mean")),
                                           "max": _num(r.get("max")), "first_ms": _num(r.get("first_ms")),
                                           "n": _num(r.get("n")), "samples": []}
    for path in sample_paths:
        for r in read_csv(path):
            s = scans.get((r["at"], r["point"]))
            if s is None or s["round"] != r["round"]:
                continue   # a scan not in the summary, or a copied round's samples
            b = s["boards"].get(r["board"])
            if b is not None:
                b["samples"].append((float(r["t_ms"]), float(r["rssi"])))
    return [s for s in scans.values() if not s["error"]]


def board_value(b, method, window_s, start_s=None):
    """One number for a board over the first window_s seconds (start_s None), or over
    [start_s, start_s + window_s); or None. Summary-only rows give their median, else mean."""
    if b is None:
        return None
    if method == "summary" or not b["samples"]:
        return b["median"] if b["median"] is not None else b["mean"]
    if start_s is None:
        vals = [r for t, r in sorted(b["samples"]) if t <= window_s * 1000]
    else:
        lo, hi = start_s * 1000, (start_s + window_s) * 1000
        vals = [r for t, r in sorted(b["samples"]) if lo <= t < hi]
    if not vals:
        return None
    if method == "median":
        return statistics.median(vals)
    if method == "moving_avg":
        return statistics.fmean(vals[-MA_K:])
    if method == "ema":
        e = vals[0]
        for v in vals[1:]:
            e = EMA_ALPHA * v + (1 - EMA_ALPHA) * e
        return e
    raise ValueError(method)


def _starts(scan, method, window_s, per_scan):
    """Window start times (s) for one scan: [None] (the first window_s seconds), or the start
    of every non-overlapping window that fits in the scan."""
    has_samples = any(b["samples"] for b in scan["boards"].values())
    if per_scan == "first" or method == "summary" or not has_samples or not window_s or not scan.get("scan_ms"):
        return [None]
    count = max(1, int((scan["scan_ms"] + 50) // (window_s * 1000)))   # +50 ms: a 29.98 s scan holds 10 x 3 s
    return [i * window_s for i in range(count)]


def scan_values(scans, boards, method, window_s, per_scan="first"):
    """[(scan, [value per board])], one entry per window (see _starts)."""
    out = []
    for s in scans:
        for start in _starts(s, method, window_s, per_scan):
            out.append((s, [board_value(s["boards"].get(code), method, window_s, start) for code in boards]))
    return out


def upper95(k, n):
    """95% upper bound of a rate seen as k of n (Wilson); 3/n style bound when k = 0."""
    if not n:
        return None
    z = 1.96
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + spread) / (1 + z * z / n))


def rates(pairs, accept):
    inside = [accept(v) for s, v in pairs if s["inside"]]
    outside = [accept(v) for s, v in pairs if not s["inside"]]
    tar = sum(inside) / len(inside) if inside else None
    far = sum(outside) / len(outside) if outside else None
    return {"TAR": tar, "FRR": None if tar is None else 1 - tar, "FAR": far,
            "FRR_up": upper95(len(inside) - sum(inside), len(inside)) if inside else None,
            "FAR_up": upper95(sum(outside), len(outside)) if outside else None,
            "n_in": len(inside), "n_out": len(outside)}


def score_methods(boards):
    def strongest(v):
        heard = [x for x in v if x is not None]
        return max(heard) if heard else None

    def average(v):
        return sum(FLOOR if x is None else x for x in v) / len(v)

    return {"strongest": strongest, "average": average}


def best_single(pairs, score):
    """Threshold with the best TAR - FAR on these scans (ties: lower FAR, then higher threshold)."""
    best = None
    for t in THRESHOLDS:
        r = rates(pairs, lambda v: (score(v) is not None and score(v) >= t))
        if r["TAR"] is None or r["FAR"] is None:
            return None
        key = (r["TAR"] - r["FAR"], -r["FAR"], t)
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


def margin(pairs, score):
    ins = [score(v) for s, v in pairs if s["inside"]]
    outs = [score(v) for s, v in pairs if not s["inside"]]
    ins = [x if x is not None else FLOOR for x in ins]
    outs = [x for x in outs if x is not None]
    if not ins or not outs:
        return None
    return min(ins) - max(outs)


def fmt(x, pct=False):
    if x is None:
        return "-"
    return f"{x * 100:.0f}%" if pct else f"{x:.1f}"


def _rate_cols(r):
    return (f"{fmt(r['TAR'], True):>6}{fmt(r['FAR'], True):>6}{fmt(r['FRR'], True):>6}"
            f"{fmt(r['FAR_up'], True):>8}{fmt(r['FRR_up'], True):>8}")


def evaluate(scans, boards, methods, windows, out, per_scan="first", policy=None):
    calib = [s for s in scans if s["purpose"] != "validate"]
    valid = [s for s in scans if s["purpose"] == "validate"]
    if not valid:
        out("  ! no 'validate' scans: thresholds are scored on the same scans they were chosen on (optimistic)")
        valid = calib
    detected = [s for s in scans if s["inside"]]
    if detected:
        hit = [s for s in detected if s["boards"]]
        firsts = sorted(min(b["first_ms"] for b in s["boards"].values() if b["first_ms"] is not None)
                        for s in hit if any(b["first_ms"] is not None for b in s["boards"].values()))
        out(f"  detection inside: {len(hit)}/{len(detected)} scans heard a room board; time to first board "
            f"median {fmt(statistics.median(firsts) / 1000 if firsts else None)} s, "
            f"worst {fmt(firsts[-1] / 1000 if firsts else None)} s")
    out(f"  scans: calibrate {len(calib)} (in {sum(s['inside'] for s in calib)}, out {sum(not s['inside'] for s in calib)}),"
        f" validate {len(valid) if valid is not calib else 0}; windows per scan: {per_scan}")
    out(f"  {'filter':<11}{'window':>7}  {'combine':<10}{'thr':>6}  {'margin cal':>10}{'margin val':>11}"
        f"{'TAR':>6}{'FAR':>6}{'FRR':>6}{'FAR<=':>8}{'FRR<=':>8}   (val windows in/out)")
    for method in methods:
        for w in (windows if method != "summary" else [None]):
            pc = scan_values(calib, boards, method, w or 0, per_scan)
            pv = scan_values(valid, boards, method, w or 0, per_scan)
            for name, score in score_methods(boards).items():
                t = best_single(pc, score)
                if t is None:
                    out(f"  {method:<11}{fmt(w):>7}  {name:<10}  needs inside and outside scans")
                    continue
                r = rates(pv, lambda v: score(v) is not None and score(v) >= t)
                out(f"  {method:<11}{fmt(w):>7}  {name:<10}{t:>6}  {fmt(margin(pc, score)):>10}{fmt(margin(pv, score)):>11}"
                    f"{_rate_cols(r)}   ({r['n_in']}/{r['n_out']})")
            if len(boards) == 2:
                dual(pc, pv, method, w, out)
                weighted(pc, pv, method, w, out)
    if policy and "median" in methods:
        for w in windows:
            policy_table(valid, boards, w, policy, per_scan, out)
            point_table(valid, boards, w, policy[0], per_scan, out)


def dual(pc, pv, method, w, out):
    """Accept when board A >= tA or board B >= tB; tA, tB chosen on the calibrate scans."""
    best = None
    for ta in THRESHOLDS:
        for tb in THRESHOLDS:
            acc = (lambda v, ta=ta, tb=tb: (v[0] is not None and v[0] >= ta) or (v[1] is not None and v[1] >= tb))
            r = rates(pc, acc)
            if r["TAR"] is None or r["FAR"] is None:
                return
            key = (r["TAR"] - r["FAR"], -r["FAR"], ta + tb)
            if best is None or key > best[0]:
                best = (key, ta, tb)
    _, ta, tb = best
    r = rates(pv, lambda v: (v[0] is not None and v[0] >= ta) or (v[1] is not None and v[1] >= tb))
    out(f"  {method:<11}{fmt(w):>7}  {'dual':<10}{ta:>3}/{tb:<3} {'-':>10}{'-':>11}{_rate_cols(r)}")


def weighted(pc, pv, method, w, out):
    """score = a*A + (1-a)*B (a board not heard = FLOOR); a and the threshold chosen on calibrate."""
    best = None
    for i in range(11):
        a = i / 10
        score = (lambda v, a=a: a * (FLOOR if v[0] is None else v[0]) + (1 - a) * (FLOOR if v[1] is None else v[1]))
        t = best_single(pc, score)
        if t is None:
            return
        r = rates(pc, lambda v: score(v) >= t)
        key = (r["TAR"] - r["FAR"], -r["FAR"])
        if best is None or key > best[0]:
            best = (key, a, t, score)
    _, a, t, score = best
    r = rates(pv, lambda v: score(v) >= t)
    out(f"  {method:<11}{fmt(w):>7}  {'w A=' + format(a, '.1f'):<10}{t:>6}  {fmt(margin(pc, score)):>10}"
        f"{fmt(margin(pv, score)):>11}{_rate_cols(r)}")


def policy_levels(value, verified, flag):
    if value is not None and value >= verified:
        return "VERIFIED"
    if value is not None and value >= flag:
        return "FLAG"
    return "RETRY"


def policy_table(scans, boards, w, policy, per_scan, out):
    """Share of VERIFIED / FLAG / RETRY windows inside and outside (median filter), per combine method."""
    verified, flag = policy
    pairs = scan_values(scans, boards, "median", w, per_scan)
    out(f"  policy (median, {fmt(w)} s): VERIFIED >= {verified} > FLAG >= {flag} > RETRY")
    for name, score in score_methods(boards).items():
        for inside in (True, False):
            levels = [policy_levels(score(v), verified, flag) for s, v in pairs if s["inside"] == inside]
            if not levels:
                continue
            share = {k: levels.count(k) / len(levels) for k in ("VERIFIED", "FLAG", "RETRY")}
            out(f"    {name:<10}{'inside' if inside else 'outside':<8} n={len(levels):<4}"
                + "".join(f"{k} {fmt(share[k], True):>5}  " for k in share))


def point_table(scans, boards, w, verified, per_scan, out):
    """Per point (strongest board, median filter): windows, min / median / max, share >= verified."""
    score = score_methods(boards)["strongest"]
    by = defaultdict(list)
    for s, v in scan_values(scans, boards, "median", w, per_scan):
        by[(s["inside"], s["point"])].append(score(v))
    out(f"  per point (strongest, median, {fmt(w)} s): n  min  median  max  >= {verified}")
    for (inside, point), vals in sorted(by.items(), key=lambda kv: (not kv[0][0], kv[0][1])):
        heard = sorted(x if x is not None else FLOOR for x in vals)
        out(f"    {'in ' if inside else 'OUT'} {point:<4} {len(heard):>3} {heard[0]:>6.1f} "
            f"{statistics.median(heard):>7.1f} {heard[-1]:>6.1f}  {fmt(sum(x >= verified for x in heard) / len(heard), True):>5}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", nargs="+", required=True, help="summary CSV(s) from the survey page")
    ap.add_argument("--samples", nargs="*", default=[], help="samples CSV(s) (one row per RSSI value)")
    ap.add_argument("--room", default="6601")
    ap.add_argument("--windows", default="3,5,8", help="seconds of each window used by the filters")
    ap.add_argument("--by", default="tx_dbm,door,antenna", help="report each group of these fields separately")
    ap.add_argument("--per-scan", choices=("all", "first"), default="all",
                    help="all: every non-overlapping window of a scan; first: only the first window")
    ap.add_argument("--policy", default="-65,-70", help="VERIFIED,FLAG lower limits in dBm ('' = no policy table)")
    args = ap.parse_args(argv)

    scans = load(args.summary, args.samples, args.room)
    if not scans:
        print("no scans")
        return 1
    boards = sorted({code for s in scans for code in s["boards"]})
    windows = [float(x) for x in args.windows.split(",") if x.strip()]
    policy = tuple(float(x) for x in args.policy.split(",")) if args.policy.strip() else None
    has_samples = any(b["samples"] for s in scans for b in s["boards"].values())
    methods = ["median", "moving_avg", "ema"] if has_samples else ["summary"]
    fields = [f for f in args.by.split(",") if f]
    groups = defaultdict(list)
    for s in scans:
        groups[tuple(s.get(f, "") for f in fields)].append(s)

    print(f"boards: {', '.join(boards)}   filters: {', '.join(methods)}"
          + ("" if has_samples else "  (no samples: each scan's stored median, or mean for rows before v2)"))
    print(f"a board not heard counts as {FLOOR} dBm in 'average' and 'weighted'; FAR/FRR are per window, "
          "'<=' columns are 95% upper bounds (windows of one scan are not independent: optimistic)")
    print("fingerprinting: not attempted (needs many more labelled outside points than one round has)")
    for key in sorted(groups, key=str):
        label = ", ".join(f"{f}={v or '?'}" for f, v in zip(fields, key))
        phones = sorted({s["phone"] for s in groups[key] if s["phone"]})
        print(f"\n[{label}]  phones: {', '.join(phones) or '?'}")
        evaluate(groups[key], boards, methods, windows, print, per_scan=args.per_scan, policy=policy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
