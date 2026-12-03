"""scripts/rssi_eval.py: filters, copied rounds, thresholds from measured CSV rows (Phase 25, 2026-12-03),
non-overlapping windows, upper bounds, the three-level policy and the per-point table (Phase 27a)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from app.services import signal_survey as survey

_spec = importlib.util.spec_from_file_location(
    "rssi_eval", Path(__file__).resolve().parents[1] / "scripts" / "rssi_eval.py")
rssi_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rssi_eval)


def scan(point, a=None, b=None, purpose="calibrate"):
    boards = []
    for code, samples in (("6601A", a), ("6601B", b)):
        if samples is not None:
            boards.append({"code": code, "samples": [[i * 100, r] for i, r in enumerate(samples)]})
    return survey.clean({"point": point, "scan_ms": 10000, "tx_dbm": 9, "purpose": purpose, "boards": boards})


class EvalTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.d = Path(self.dir.name)

    def write(self, rows, name=survey.FILE):
        with open(self.d / name, "w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                row["at"] = f"2026-12-03T10:00:{i:02d}+07:00"
                f.write(__import__("json").dumps(row) + "\n")

    def csvs(self, names):
        summary, samples = self.d / "s.csv", self.d / "x.csv"
        summary.write_text(survey.export_csv(self.d, names), encoding="utf-8")
        samples.write_text(survey.export_csv(self.d, names, samples=True), encoding="utf-8")
        return [str(summary)], [str(samples)]

    def test_filters_over_a_window(self):
        b = {"median": None, "mean": None, "samples": [(0, -60), (1000, -70), (2000, -80), (9000, -40)]}
        self.assertEqual(rssi_eval.board_value(b, "median", 3), -70)
        self.assertEqual(rssi_eval.board_value(b, "moving_avg", 3), -70)
        self.assertAlmostEqual(rssi_eval.board_value(b, "ema", 3), 0.3 * -80 + 0.7 * (0.3 * -70 + 0.7 * -60))
        self.assertIsNone(rssi_eval.board_value({"median": None, "mean": None, "samples": [(5000, -50)]}, "median", 3))

    def test_a_copied_round_is_counted_once(self):
        rows = [scan("1", a=[-60] * 5), scan("O1", a=[-80] * 5)]
        self.write([dict(r) for r in rows])
        self.write([dict(r) for r in rows], "signal_survey-copy.jsonl")
        summary, samples = self.csvs(survey.rounds(self.d))
        scans = rssi_eval.load(summary, samples, "6601")
        self.assertEqual(len(scans), 2)
        self.assertEqual(len(next(s for s in scans if s["point"] == "1")["boards"]["6601A"]["samples"]), 5)

    def test_separated_rooms_give_a_positive_margin_and_no_errors(self):
        self.write([scan("1", a=[-55, -57], b=[-70]), scan("2", a=[-75], b=[-58, -60]),
                    scan("O1", a=[-78, -80], b=[-82]), scan("C3", b=[-85]),
                    scan("3", a=[-56], purpose="validate"), scan("O2", a=[-79], purpose="validate")])
        summary, samples = self.csvs([survey.FILE])
        out = []
        scans = rssi_eval.load(summary, samples, "6601")
        rssi_eval.evaluate(scans, ["6601A", "6601B"], ["median"], [3], out.append)
        strongest = next(line for line in out if " strongest" in line)
        cols = strongest.split()
        # margin on calibrate: weakest inside -59 (point 2, B median) - strongest outside -79
        # (O1, A median) = 20; validate: -56 - -79 = 23; then TAR, FAR, FRR
        self.assertEqual(cols[4:9], ["20.0", "23.0", "100%", "0%", "0%"])

    def test_overlap_is_reported_not_hidden(self):
        self.write([scan("BL", a=[-66], b=[-62]), scan("O2", a=[-62], b=[-67])])
        summary, samples = self.csvs([survey.FILE])
        scans = rssi_eval.load(summary, samples, "6601")
        score = rssi_eval.score_methods(["6601A", "6601B"])["strongest"]
        pairs = rssi_eval.scan_values(scans, ["6601A", "6601B"], "median", 10)
        self.assertEqual(rssi_eval.margin(pairs, score), 0)


    def test_a_scan_splits_into_non_overlapping_windows(self):
        # 10 s scan, samples every 100 ms: A loud in the first 3 s, quiet afterwards
        row = scan("1", a=[-50] * 30 + [-80] * 70)
        self.write([row])
        summary, samples = self.csvs([survey.FILE])
        s = rssi_eval.load(summary, samples, "6601")[0]
        first = rssi_eval.scan_values([s], ["6601A"], "median", 3, "first")
        every = rssi_eval.scan_values([s], ["6601A"], "median", 3, "all")
        self.assertEqual([v for _, v in first], [[-50]])
        self.assertEqual([v for _, v in every], [[-50], [-80], [-80]])   # 0-3, 3-6, 6-9 s; 9-10 s does not fit

    def test_upper_bound_is_above_the_rate_seen(self):
        self.assertAlmostEqual(rssi_eval.upper95(0, 30), 0.114, places=3)
        self.assertGreater(rssi_eval.upper95(1, 50), 0.02)
        self.assertIsNone(rssi_eval.upper95(0, 0))

    def test_policy_levels_and_tables(self):
        self.assertEqual(rssi_eval.policy_levels(-60, -65, -70), "VERIFIED")
        self.assertEqual(rssi_eval.policy_levels(-65, -65, -70), "VERIFIED")
        self.assertEqual(rssi_eval.policy_levels(-68, -65, -70), "FLAG")
        self.assertEqual(rssi_eval.policy_levels(-71, -65, -70), "RETRY")
        self.assertEqual(rssi_eval.policy_levels(None, -65, -70), "RETRY")
        self.write([scan("BL", a=[-62] * 50, purpose="validate"), scan("O1", a=[-68] * 50, purpose="validate")])
        summary, samples = self.csvs([survey.FILE])
        scans = rssi_eval.load(summary, samples, "6601")
        out = []
        rssi_eval.policy_table(scans, ["6601A"], 3, (-65, -70), "first", out.append)
        rssi_eval.point_table(scans, ["6601A"], 3, -65, "first", out.append)
        text = "\n".join(out)
        self.assertRegex(text, r"strongest\s+inside\s+n=1\s+VERIFIED\s+100%")
        self.assertRegex(text, r"strongest\s+outside\s+n=1\s+VERIFIED\s+0%\s+FLAG\s+100%")
        self.assertRegex(text, r"OUT O1\s+1\s+-68.0\s+-68.0\s+-68.0\s+0%")

    def test_command_line_runs_on_a_round(self):
        self.write([scan("1", a=[-55] * 40, b=[-60] * 40), scan("O1", a=[-78] * 40),
                    scan("3", a=[-57] * 40, purpose="validate"), scan("O2", a=[-79] * 40, purpose="validate")])
        summary, samples = self.csvs([survey.FILE])
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = rssi_eval.main(["--summary", *summary, "--samples", *samples, "--windows", "3"])
        self.assertEqual(code, 0)
        self.assertIn("policy (median, 3.0 s)", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
