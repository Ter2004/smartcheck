"""Inside/outside separation from signal-survey CSVs (Phase 25, 2026-12-03).

Reads the CSVs from /admin/signal-survey/export.csv and reports, from measured data
only, how well RSSI separates points inside room 6601 from points outside it:

  * filters (samples CSV only): median, moving average of the last K samples and an
    exponential moving average, each over the first W seconds of a scan;
  * ways to combine the two boards: strongest, average, dual threshold, weighted;
  * thresholds chosen on the "calibrate" scans and then checked on the "validate" scans:
    TAR, FAR, FRR, detection rate, separation margin, time to first board.

Nothing here changes a check-in. Fingerprinting is not attempted: it needs far more
labelled outside points than a survey round collects (it is reported as such).

Usage:
  python scripts/rssi_eval.py --summary all.csv [--samples all-samples.csv]
         [--room 6601] [--windows 3,5,8,10] [--by tx_dbm,door]
"""
import argparse
import csv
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


def board_value(b, method, window_s):
    """One number for a board in a scan, or None. Summary-only rows give their median, else mean."""
    if b is None:
        return None
    if method == "summary" or not b["samples"]:
        return b["median"] if b["median"] is not None else b["mean"]
    vals = [r for t, r in sorted(b["samples"]) if t <= window_s * 1000]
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


def scan_values(scans, boards, method, window_s):
    out = []
    for s in scans:
        vals = [board_value(s["boards"].get(code), method, window_s) for code in boards]
        out.append((s, vals))
    return out


def rates(pairs, accept):
    inside = [accept(v) for s, v in pairs if s["inside"]]
    outside = [accept(v) for s, v in pairs if not s["inside"]]
    tar = sum(inside) / len(inside) if inside else None
    far = sum(outside) / len(outside) if outside else None
    return {"TAR": tar, "FRR": None if tar is None else 1 - tar, "FAR": far,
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


def evaluate(scans, boards, methods, windows, out):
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
        f" validate {len(valid) if valid is not calib else 0}")
    out(f"  {'filter':<11}{'window':>7}  {'combine':<10}{'thr':>6}  {'margin cal':>10}{'margin val':>11}"
        f"{'TAR':>6}{'FAR':>6}{'FRR':>6}")
    for method in methods:
        for w in (windows if method != "summary" else [None]):
            pc = scan_values(calib, boards, method, w or 0)
            pv = scan_values(valid, boards, method, w or 0)
            for name, score in score_methods(boards).items():
                t = best_single(pc, score)
                if t is None:
                    out(f"  {method:<11}{fmt(w):>7}  {name:<10}  needs inside and outside scans")
                    continue
                r = rates(pv, lambda v: score(v) is not None and score(v) >= t)
                out(f"  {method:<11}{fmt(w):>7}  {name:<10}{t:>6}  {fmt(margin(pc, score)):>10}{fmt(margin(pv, score)):>11}"
                    f"{fmt(r['TAR'], True):>6}{fmt(r['FAR'], True):>6}{fmt(r['FRR'], True):>6}")
            if len(boards) == 2:
                dual(pc, pv, method, w, out)
                weighted(pc, pv, method, w, out)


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
    out(f"  {method:<11}{fmt(w):>7}  {'dual':<10}{ta:>3}/{tb:<3} {'-':>10}{'-':>11}"
        f"{fmt(r['TAR'], True):>6}{fmt(r['FAR'], True):>6}{fmt(r['FRR'], True):>6}")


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
        f"{fmt(margin(pv, score)):>11}{fmt(r['TAR'], True):>6}{fmt(r['FAR'], True):>6}{fmt(r['FRR'], True):>6}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", nargs="+", required=True, help="summary CSV(s) from the survey page")
    ap.add_argument("--samples", nargs="*", default=[], help="samples CSV(s) (one row per RSSI value)")
    ap.add_argument("--room", default="6601")
    ap.add_argument("--windows", default="3,5,8,10", help="seconds of each scan used by the filters")
    ap.add_argument("--by", default="tx_dbm,door", help="report each group of these fields separately")
    args = ap.parse_args(argv)

    scans = load(args.summary, args.samples, args.room)
    if not scans:
        print("no scans")
        return 1
    boards = sorted({code for s in scans for code in s["boards"]})
    windows = [float(x) for x in args.windows.split(",") if x.strip()]
    has_samples = any(b["samples"] for s in scans for b in s["boards"].values())
    methods = ["median", "moving_avg", "ema"] if has_samples else ["summary"]
    fields = [f for f in args.by.split(",") if f]
    groups = defaultdict(list)
    for s in scans:
        groups[tuple(s.get(f, "") for f in fields)].append(s)

    print(f"boards: {', '.join(boards)}   filters: {', '.join(methods)}"
          + ("" if has_samples else "  (no samples: each scan's stored median, or mean for rows before v2)"))
    print(f"a board not heard counts as {FLOOR} dBm in 'average' and 'weighted'; FAR/FRR are per scan")
    print("fingerprinting: not attempted (needs many more labelled outside points than one round has)")
    for key in sorted(groups, key=str):
        label = ", ".join(f"{f}={v or '?'}" for f, v in zip(fields, key))
        phones = sorted({s["phone"] for s in groups[key] if s["phone"]})
        print(f"\n[{label}]  phones: {', '.join(phones) or '?'}")
        evaluate(groups[key], boards, methods, windows, print)
    return 0


if __name__ == "__main__":
    sys.exit(main())
