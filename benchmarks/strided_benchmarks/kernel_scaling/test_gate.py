import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


GATE = Path(__file__).with_name("gate.py")
RECORD = Path(__file__).resolve().parent / "results" / "kernel-scaling-minisforum-99b5b9e137cc"
DEMO = RECORD / "gate-demo"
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
    """A row of the complete set that is absent fails
    (tensor4all/strided-rs-benchmark-suite#41 item 1)."""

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
            # The hint has to name OUTPUT_DIR: without it run.sh writes the
            # manifest into data/results/kernel-scaling-<rev>, not here.
            self.assertIn("regenerate it with OUTPUT_DIR=" + directory + " run.sh manifest", result.stderr)
            self.assertIn("writes to data/results/kernel-scaling-<rev>", result.stderr)

    def test_suite_is_a_parameter(self):
        # A single-thread smoke directory is complete for its own profile, and
        # a bad spec is refused instead of silently checking nothing.
        with tempfile.TemporaryDirectory() as directory:
            self.run_suite(directory, 1, [("x", "typed", 1, 100, 11)])
            default = run_gate([directory])
            self.assertEqual(default.returncode, 1, default.stdout + default.stderr)
            self.assertIn("(m) " + os.path.join(directory, "rust_4t.csv"), default.stdout)
            smoke = run_gate([directory, "--suite", "rust:1"])
            self.assertEqual(smoke.returncode, 0, smoke.stdout + smoke.stderr)
            self.assertIn("scope: complete suite, 1 expected row(s), 1 measured", smoke.stdout)
            self.assertIn("no flags", smoke.stdout)
            bad = run_gate([directory, "--suite", "rust"])
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("is not a LANG:THREADS[,...] run set", bad.stderr)

    def test_suite_at_another_thread_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            for language in ("rust", "julia"):
                for threads in (2, 8):
                    self.run_suite(directory, threads,
                                   [(f"x_{language}_{threads}", "typed", threads, 100, 11)],
                                   language=language)
            result = run_gate([directory, "--suite", "rust:2,rust:8,julia:2,julia:8"])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("scope: complete suite, 4 expected row(s), 4 measured", result.stdout)
            self.assertNotIn("missing run(s)", result.stdout)

    def test_each_directory_is_checked_against_its_own_manifests(self):
        # The before/after use: a row that `before` lost must be flagged even
        # though `after` still has it, and a row only `after` measures that
        # `after`'s own manifest does not declare is extra there.
        with tempfile.TemporaryDirectory() as root:
            before = os.path.join(root, "before")
            after = os.path.join(root, "after")
            os.mkdir(before)
            os.mkdir(after)
            for language, threads in SUITE:
                rows = [(f"x_{language}", "typed", threads, 100, 11),
                        (f"x_{language}", "erased", threads, 100, 11)]
                self.run_suite(before, threads, rows, language=language)
                write_manifest(Path(before) / f"manifest_{language}_{threads}t.csv",
                               rows + [(f"y_{language}", "typed", threads, 0, 0)])
                self.run_suite(after, threads,
                               rows + [(f"y_{language}", "typed", threads, 100, 11),
                                       (f"z_{language}", "typed", threads, 100, 11)],
                               language=language)
                write_manifest(Path(after) / f"manifest_{language}_{threads}t.csv",
                               rows + [(f"y_{language}", "typed", threads, 0, 0)])
            result = run_gate([before, after])
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertNotIn("no flags", result.stdout)
            self.assertIn(f"(m) y_rust typed 4T [{before}]", result.stdout)
            self.assertIn(f"(x) z_rust typed 4T [{after}]", result.stdout)
            self.assertNotIn(f"(m) y_rust typed 4T [{after}]", result.stdout)
            self.assertIn("scope: complete suite, 24 expected row(s), 24 measured", result.stdout)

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
    """The false pass recorded in the committed run of `strided-rs` 99b5b9e137cc.

    The record is `results/kernel-scaling-minisforum-99b5b9e137cc` (the run was
    written to `data/results/kernel-scaling-99b5b9e137cc` and committed under a
    host-labelled name). Its `rust_1t.csv` holds all 280 rows of
    `manifest_rust_1t.csv`; the 276-row file is `gate-demo/truncated.csv`, the
    same run as a kill during the `replay_perm_r8` case leaves it. The gate of
    tensor4all/strided-rs-benchmark-suite#41 used to print "no flags" and exit
    0 for that CSV, because it looked only at the rows present. The rows of the
    truncated run carry their own ratio flags, but not one of them names the
    four missing rows, so the row set is the only layer that sees the cut.
    """

    def test_the_record_covers_every_declared_row(self):
        result = run_gate([str(RECORD)])
        self.assertIn("scope: complete suite, 918 expected row(s), 918 measured", result.stdout)
        self.assertNotIn("absent row(s)", result.stdout)
        self.assertNotIn("undeclared row(s)", result.stdout)
        self.assertNotIn("missing run(s)", result.stdout)

    def test_truncated_demo_run_fails_the_subset(self):
        result = run_gate([str(DEMO / "truncated.csv"), "--partial",
                           "--manifest", str(DEMO / "truncated_manifest.csv")])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("no flags", result.stdout)
        self.assertIn("scope: partial, 280 expected row(s), 276 measured", result.stdout)
        self.assertIn("4 absent row(s)", result.stdout)
        for variant in ("raw", "typed", "replay", "replay_uninit"):
            self.assertIn(f"(m) replay_perm_r8 {variant} 1T", result.stdout)

    def test_the_same_rows_have_no_row_set_flag_when_the_manifest_matches(self):
        # The measured rows have ratio flags of their own (exit 1), but no row
        # of the subset is absent and none is undeclared.
        result = run_gate([str(DEMO / "measured.csv"), "--partial",
                           "--manifest", str(DEMO / "measured_manifest.csv")])
        self.assertIn("scope: partial, 276 expected row(s), 276 measured", result.stdout)
        self.assertNotIn("absent row(s)", result.stdout)
        self.assertNotIn("undeclared row(s)", result.stdout)
        self.assertNotIn("no flags", result.stdout)


if __name__ == "__main__":
    unittest.main()
