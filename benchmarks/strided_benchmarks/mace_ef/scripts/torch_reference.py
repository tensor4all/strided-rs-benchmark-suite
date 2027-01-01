#!/usr/bin/env python3
"""f64 energy and forces of the original checkpoint, as rows for check_ef.py.

    python3.11 scripts/torch_reference.py CHECKPOINT INPUT.extxyz OUT.jsonl

Environment of the export: torch 2.8.0, e3nn 0.4.4, mace-torch 0.3.16 (or the
mace checkout at 4d2da094 on PYTHONPATH). The checkpoint is a pickle; its hash
is checked before it is opened.
"""
import hashlib
import json
import sys

CHECKPOINT = "2f2be696351ac9e94fbe01cdfb6f017679acdbd2db7645209ef55fec9826b012"
checkpoint, source, out = sys.argv[1:]
with open(checkpoint, "rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != CHECKPOINT:
        sys.exit("not the expected checkpoint")

import ase.io  # noqa: E402
import torch  # noqa: E402
from mace import data  # noqa: E402
from mace.tools import torch_geometric, utils  # noqa: E402

torch.set_default_dtype(torch.float64)
model = torch.load(checkpoint, map_location="cpu", weights_only=False).double().eval()
for p in model.parameters():
    p.requires_grad_(False)
table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
with open(source, "rb") as f:
    subset = hashlib.file_digest(f, "sha256").hexdigest()

with open(out, "x") as f:
    for index, atoms in enumerate(ase.io.read(source, index=":", format="extxyz")):
        config = data.config_from_atoms(atoms, head_name="Default")
        item = data.AtomicData.from_config(config, z_table=table, cutoff=float(model.r_max))
        batch = next(iter(torch_geometric.dataloader.DataLoader([item], batch_size=1)))
        result = model(batch.to_dict(), compute_force=True, compute_stress=False)
        row = dict(
            subset_sha256=subset, index=index, natoms=len(atoms), species=atoms.get_chemical_symbols(),
            dtype="f64", mode="direct", path="torch_f64", edges=int(batch["edge_index"].shape[1]),
            energy=float(result["energy"]), forces=result["forces"].tolist(), stress=None,
            torch=torch.__version__)
        f.write(json.dumps(row) + "\n")
        print(index, len(atoms), row["edges"], row["energy"])
