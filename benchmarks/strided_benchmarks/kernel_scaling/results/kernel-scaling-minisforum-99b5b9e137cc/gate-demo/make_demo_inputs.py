#!/usr/bin/env python3
"""Build the inputs for the false-pass demonstration of
(tensor4all/strided-rs-benchmark-suite#41).

Three files, all derived from the recorded 1T rust run in this directory:

* `one_row.csv`      - one `typed` 1T row: the shape of CSV the issue says the
                       gate accepted (`no flags`, exit 0).
* `truncated.csv`    - the full 1T run minus the four `replay_perm_r8` rows,
                       i.e. what a run killed during its last case left behind.
                       Its manifest still declares those four rows.
* `measured.csv`     - the same rows as `truncated.csv`, for the check that a
                       subset is accepted once its own manifest matches.
"""
import csv
import sys

record, outdir = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(f"{record}/rust_1t.csv")))
manifest = list(csv.DictReader(open(f"{record}/manifest_rust_1t.csv")))

fields = ["case", "variant", "threads", "median_ns", "samples"]
mfields = ["case", "variant", "threads"]


def write(path, rs, fs):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fs)
        w.writeheader()
        w.writerows(rs)


one = [r for r in rows if r["case"] == "ew_add_f64_contig" and r["variant"] == "typed"]
write(f"{outdir}/one_row.csv", one[:1], fields)

kept = [r for r in rows if r["case"] != "replay_perm_r8"]
write(f"{outdir}/truncated.csv", kept, fields)
write(f"{outdir}/truncated_manifest.csv", manifest, mfields)
write(f"{outdir}/measured.csv", kept, fields)
write(
    f"{outdir}/measured_manifest.csv",
    [r for r in manifest if r["case"] != "replay_perm_r8"],
    mfields,
)
print(f"{len(rows)} rows, {len(manifest)} manifest rows -> {outdir}")
