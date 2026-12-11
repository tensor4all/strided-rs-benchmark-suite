import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


GATE = Path(__file__).with_name("gate.py")
HEADER = ("case", "variant", "threads", "median_ns", "samples")
MANIFEST_HEADER = ("case", "variant", "threads")
SUITE = (("rust", 1), ("rust", 4), ("julia", 1), ("julia", 4))


def write_csv(path, rows):
    with Path(path).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        writer.writerows(rows)


def write_manifest(path, rows):
    with Path(path).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(MANIFEST_HEADER)
        for case, variant, threads, *_ in rows:
            writer.writerow((case, variant, threads))


def run_gate(args):
    return subprocess.run(
        [sys.executable, str(GATE), *args],
        text=True, capture_output=True, check=False,
    )


class GateTest(unittest.TestCase):
    def run_subset(self, rows, *options, manifest=None):
        """A selected subset: one CSV plus the explicit manifest declaring it."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            write_csv(path, rows)
            declared = Path(directory) / "manifest.csv"
            write_manifest(declared, rows if manifest is None else manifest)
            return run_gate([str(path), "--partial", "--manifest", str(declared), *options])

    def run_suite(self, directory, threads, rows, language="rust"):
        write_csv(Path(directory) / f"{language}_{threads}t.csv", rows)
        write_manifest(Path(directory) / f"manifest_{language}_{threads}t.csv", rows)


class TypedErasedGateTest(GateTest):
    def test_opt_in_and_boundaries(self):
        rows = [(case, variant, 1, ns, 11)
                for case, typed in (("below", 124), ("equal", 125), ("above", 126))
                for variant, ns in (("typed", typed), ("erased", 100))]
        default = self.run_subset(rows)
        self.assertEqual(default.returncode, 0, default.stdout + default.stderr)
        self.assertNotIn("(b2)", default.stdout)
        enabled = self.run_subset(rows, "--typed-erased-check")
        self.assertEqual(enabled.returncode, 1, enabled.stdout + enabled.stderr)
        self.assertIn("(b2) above 1T: typed/erased = 1.260 > 1.25", enabled.stdout)
        self.assertNotIn("(b2) below", enabled.stdout)
        self.assertNotIn("(b2) equal", enabled.stdout)
        self.assertEqual(self.run_subset(rows, "--typed-erased-check", "--report-only").returncode, 0)
        self.assertEqual(self.run_subset(rows, "--typed-erased-check", "--typed-erased", "1.3").returncode, 0)
        self.assertEqual(self.run_subset(rows, "--typed-erased", "1.0").returncode, 0)

    def test_minimum_applies_to_typed_numerator(self):
        rows = [("x", "typed", 1, 126, 11), ("x", "erased", 1, 100, 11)]
        for cutoff, expected in (("110", 1), ("126", 1), ("127", 0)):
            result = self.run_subset(rows, "--typed-erased-check", "--min-ns", cutoff)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            self.assertEqual("(b2) x" in result.stdout, expected == 1)

    def test_only_exact_variant_and_thread_pairs(self):
        rows = [("x", "typed", 1, 126, 11), ("x", "erased", 4, 100, 11),
                ("y", "typed", 1, 126, 11), ("y", "erased_uninit", 1, 100, 11)]
        result = self.run_subset(rows, "--typed-erased-check")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("  (b2) ", result.stdout)

    def test_zero_erased_median_is_flagged(self):
        rows = [("x", "typed", 1, 126, 11), ("x", "erased", 1, 0, 11)]
        result = self.run_subset(rows, "--typed-erased-check", "--report-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("(b2) x 1T: typed/erased = inf", result.stdout)

    def test_existing_flags_and_last_row_wins(self):
        rows = [("x", "typed", 1, 100, 11), ("x", "typed", 1, 126, 11),
                ("x", "erased", 1, 100, 11), ("x", "erased_uninit", 1, 200, 11)]
        result = self.run_subset(rows, "--typed-erased-check")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("(b) x 1T: erased_uninit/typed", result.stdout)
        self.assertEqual(result.stdout.count("(b2) x 1T:"), 1)
        self.assertIn("bb2", result.stdout)

    def test_replay_variants_are_compared_with_typed_and_raw(self):
        rows = [("r", "typed", 4, 100, 11), ("r", "raw", 4, 80, 11),
                ("r", "replay", 4, 130, 11), ("r", "replay_uninit", 4, 110, 11)]
        result = self.run_subset(rows)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("(b) r 4T: replay/typed", result.stdout)
        self.assertNotIn("(b) r 4T: replay_uninit/typed", result.stdout)
        self.assertIn("(c) r 4T: replay", result.stdout)


class RowSetGateTest(GateTest):
    """strided-rs#41 item 1: a row of the complete set that is absent fails."""

    def test_one_row_csv_no_longer_passes(self):
        # The exact false pass from the issue: a single typed/1T row used to
        # report "no flags" and exit 0.
        rows = [("x", "typed", 1, 100, 11)]
        manifest = [("x", "typed", 1, 0, 0), ("x", "erased", 1, 0, 0),
                    ("x", "typed", 4, 0, 0), ("x", "erased", 4, 0, 0)]
        result = self.run_subset(rows, manifest=manifest)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("no flags", result.stdout)
        self.assertIn("3 absent row(s)", result.stdout)
        self.assertIn("(m) x erased 1T", result.stdout)
        self.assertIn("(m) x typed 4T", result.stdout)
        self.assertIn("(m) x erased 4T", result.stdout)
        self.assertIn("scope: partial, 4 expected row(s), 1 measured", result.stdout)

    def test_report_only_still_lists_absent_rows(self):
        rows = [("x", "typed", 1, 100, 11)]
        result = self.run_subset(rows, "--report-only",
                                 manifest=[("x", "typed", 1, 0, 0), ("x", "erased", 1, 0, 0)])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("(m) x erased 1T", result.stdout)

    def test_undeclared_row_is_flagged(self):
        rows = [("x", "typed", 1, 100, 11), ("x", "erased", 1, 100, 11)]
        result = self.run_subset(rows, manifest=[("x", "typed", 1, 0, 0)])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("(x) x erased 1T", result.stdout)

    def test_absent_row_survives_a_complete_subset(self):
        rows = [("x", "typed", 1, 100, 11), ("x", "erased", 1, 100, 11)]
        result = self.run_subset(rows)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("no flags", result.stdout)

    def test_subset_needs_an_explicit_manifest(self):
        rows = [("x", "typed", 1, 100, 11)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            write_csv(path, rows)
            declared = Path(directory) / "manifest.csv"
            write_manifest(declared, rows)
            bare = run_gate([str(path)])
            self.assertNotEqual(bare.returncode, 0)
            self.assertIn("complete-suite check needs the run directories", bare.stderr)
            partial = run_gate([str(path), "--partial"])
            self.assertNotEqual(partial.returncode, 0)
            self.assertIn("--partial needs an explicit --manifest", partial.stderr)
            explicit = run_gate([str(path), "--manifest", str(declared), "--partial"])
            self.assertEqual(explicit.returncode, 0, explicit.stdout + explicit.stderr)

    def test_complete_suite_requires_every_run(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [("x", "typed", 1, 100, 11)]
            self.run_suite(directory, 1, rows)
            result = run_gate([directory])
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertNotIn("(m) " + os.path.join(directory, "rust_1t.csv"), result.stdout)
            for language, threads in SUITE:
                if (language, threads) == ("rust", 1):
                    continue
                expected = os.path.join(directory, f"{language}_{threads}t.csv")
                self.assertIn(f"(m) {expected}", result.stdout)
            self.assertIn("scope: complete suite", result.stdout)

    def test_complete_suite_needs_the_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            for language, threads in SUITE:
                write_csv(Path(directory) / f"{language}_{threads}t.csv", [("x", "typed", threads, 100, 11)])
            result = run_gate([directory])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("regenerate it with run.sh manifest", result.stderr)

    def test_complete_suite_passes_when_every_run_matches_its_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            for language, threads in SUITE:
                self.run_suite(directory, threads,
                               [(f"x_{language}_{threads}", "typed", threads, 100, 11)],
                               language=language)
            result = run_gate([directory])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("scope: complete suite, 4 expected row(s), 4 measured", result.stdout)
            self.assertIn("no flags", result.stdout)

    def test_report_only_degrades_on_a_historic_directory(self):
        # A result directory recorded before the manifests existed (the tmul
        # record) stays readable with --report-only; the gating mode refuses it.
        with tempfile.TemporaryDirectory() as directory:
            for language, threads in SUITE:
                write_csv(Path(directory) / f"{language}_{threads}t.csv",
                          [(f"x_{language}_{threads}", "typed", threads, 100, 11)])
            advisory = run_gate([directory, "--report-only"])
            self.assertEqual(advisory.returncode, 0, advisory.stdout + advisory.stderr)
            self.assertIn("row-set check skipped (no manifest)", advisory.stdout)
            self.assertIn("(!) ", advisory.stdout)
            self.assertNotIn("no flags", advisory.stdout)
            self.assertNotEqual(run_gate([directory]).returncode, 0)


class RecordedRunGateTest(GateTest):
    """The false pass recorded in data/results/kernel-scaling-99b5b9e137cc.

    That rust_1t.csv holds 276 rows while manifest_rust_1t.csv declares 280:
    the run stopped before `replay_perm_r8` and the gate of strided-rs#41 said
    "no flags" and exited 0.  The cases below are the same shape (a few rows
    without any relative flag, plus four declared but unmeasured
    `replay_perm_r8` rows), so the row set alone decides the gate.
    """

    measured = [
        ("ew_add_f64_contig", "raw", 1, 44, 3),
        ("ew_add_f64_contig", "typed", 1, 45, 3),
        ("ew_add_f64_contig", "erased", 1, 45, 3),
        ("ew_add_f64_contig", "erased_uninit", 1, 45, 3),
        ("ter_select_f64_contig", "raw", 1, 58, 3),
        ("ter_select_f64_contig", "typed", 1, 58, 3),
        ("ter_select_f64_contig", "erased_uninit", 1, 48, 3),
        ("tmul_f64_2048x2048_at", "mul_into", 1, 14, 3),
        ("tmul_f64_2048x2048_at", "zip_map2_into", 1, 15, 3),
    ]
    unmeasured = [("replay_perm_r8", variant, 1, 0, 0)
                  for variant in ("raw", "typed", "replay", "replay_uninit")]

    def test_missing_replay_rows_fail_the_subset(self):
        result = self.run_subset(self.measured, manifest=self.measured + self.unmeasured)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("no flags", result.stdout)
        self.assertIn("scope: partial, 13 expected row(s), 9 measured", result.stdout)
        self.assertIn("4 absent row(s)", result.stdout)
        for variant in ("raw", "typed", "replay", "replay_uninit"):
            self.assertIn(f"(m) replay_perm_r8 {variant} 1T", result.stdout)

    def test_the_same_rows_pass_when_the_manifest_matches(self):
        result = self.run_subset(self.measured)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("scope: partial, 9 expected row(s), 9 measured", result.stdout)
        self.assertIn("no flags", result.stdout)


if __name__ == "__main__":
    unittest.main()
