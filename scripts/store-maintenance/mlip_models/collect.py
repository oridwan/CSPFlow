"""Collect the all-MLIP rebuild (D184): raw/<shard>/<model>.jsonl -> mlip_models/energies.csv (DERIVED, rebuildable).

One row per (structure, model): energy per atom, convergence, steps, final max force, volume change, space group
before and after (spglib, symprec 0.1 A, the RTDerive tolerance), GPU and timing. The composition is checked
against the start cell (a relaxation cannot change it; a mismatch means a mixed-up record).

  ~/miniconda3/envs/cspflow/bin/python -I collect.py            # all shards (smoke excluded)
  ~/miniconda3/envs/cspflow/bin/python -I collect.py --smoke    # the smoke shard only -> energies_smoke.csv
"""
import argparse, glob, json, os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import spglib
from ase.io import read

STORE = Path(os.environ.get("CSPFLOW_STORE", "/scratch/oridwan/mp-reference"))
D = STORE / "mlip_models"
MODELS = ["mattersim-1m", "mattersim-5m", "mattersim-5m-ft", "mace-mpa-0", "sevennet-mf-ompa", "uma-s",
          "grace-3l-oam-l", "esen-30m-oam", "mace-soyo-oam"]


def spg(cell, pos, num, cart=True):
    cell = np.asarray(cell)
    frac = np.linalg.solve(cell.T, np.asarray(pos).T).T if cart else np.asarray(pos)
    try:
        return spglib.get_symmetry_dataset((cell, frac % 1.0, num), symprec=0.1).number
    except Exception:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    shards = ["smoke"] if a.smoke else sorted(Path(p).stem for p in glob.glob(str(D / "shards/s[0-9]*.extxyz")))
    start = {}
    for s in shards:
        for at in read(str(D / "shards" / f"{s}.extxyz"), index=":"):
            start[at.info["id"]] = dict(shard=s, spg0=spg(at.cell.array, at.positions, at.numbers),
                                        comp=Counter(at.numbers.tolist()), chemsys=at.info.get("chemsys"))
    rows, gpus = [], {}
    for s in shards:
        for m in MODELS:
            f = D / "raw" / s / f"{m}.jsonl"
            if not f.is_file():
                continue
            gpu = None
            for line in open(f):
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if d.get("type") == "header":
                    gpu = d["gpu"].split(",")[0]
                if d.get("type") != "result":
                    continue
                st = start[d["id"]]
                r = dict(id=d["id"], mp_id=d.get("mp_id"), chemsys=st["chemsys"], shard=s, model=m,
                         natoms=d["natoms"], gpu=gpu, start=d.get("start"), spg0=st["spg0"], error=d.get("error"),
                         n_calls=d.get("n_calls"), ms_per_call=d.get("ms_per_call"), wall_s=d.get("wall_s"))
                if "error" not in d:
                    if Counter(d["numbers"]) != st["comp"]:
                        r["error"] = "composition differs from the start cell"
                    r.update(e_per_atom=d["e_per_atom"], converged=d["converged"], nsteps=d["nsteps"],
                             fmax_final=d["fmax_final"], dV_pct=100 * (d["vol"] / d["vol0"] - 1),
                             spg=spg(d["cell"], d["positions"], d["numbers"]))
                rows.append(r)   # a later line for the same (id, model) supersedes an earlier one
    df = pd.DataFrame(rows).drop_duplicates(["id", "model"], keep="last")
    out = D / ("energies_smoke.csv" if a.smoke else "energies.csv")
    df.to_csv(out, index=False)
    n = len(start)
    print(f"{out}: {len(df)} rows, {n} structures in {len(shards)} shards")
    for m in MODELS:
        g = df[df.model == m]
        ok = g[g.error.isna()]
        print(f"  {m:18s} done {len(g):5d}/{n}  errors {len(g) - len(ok):3d}  converged {ok.converged.mean() if len(ok) else 0:.3f}"
              f"  spg changed {(ok.spg != ok.spg0).sum() if len(ok) else 0:4d}  GPU-h {g.wall_s.sum() / 3600:.2f}")


if __name__ == "__main__":
    main()
