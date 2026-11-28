"""Cut the whole reference store into balanced shards for the all-MLIP rebuild (D184).

Every store structure is relaxed by every MLIP from the SAME start geometry, so each model gets a complete,
self-consistent set of reference energies (one model = one energy scale = one hull, the store's one rule applied
to MLIPs).

Start geometry, in order of preference (recorded per structure as info["start"]):
  dft_contcar  dft_relax/CONTCAR of a converged DFT relax (VASP_DONE present): the PBE minimum at our settings
  dft_poscar   dft_relax/POSCAR, the geometry the DFT relax started from (unfinished / failed DFT)
  orig         POSCAR.orig (MP geometry), when no DFT folder exists
A converged minimum does not depend on the start (R1C2 benchmark, 26 Nov 2026: re-relaxing 219 phases from a
different start moved no E_hull, median |dE| <= 0.002 meV/atom), so the choice only saves steps.

Shards are balanced by a cost proxy (natoms + 10 per structure for model-call overhead) with greedy LPT.

  ~/miniconda3/envs/cspflow/bin/python -I make_shards.py --nshards 24
"""
import argparse, json, os
from pathlib import Path

import pandas as pd
from ase.io import read, write

STORE = Path(os.environ.get("CSPFLOW_STORE", "/scratch/oridwan/mp-reference"))
OUT = STORE / "mlip_models"


def start_geometry(folder: Path):
    r = folder / "dft_relax"
    if (r / "VASP_DONE").is_file() and (r / "CONTCAR").is_file() and (r / "CONTCAR").stat().st_size:
        return r / "CONTCAR", "dft_contcar"
    if (r / "POSCAR").is_file() and (r / "POSCAR").stat().st_size:
        return r / "POSCAR", "dft_poscar"
    if (folder / "POSCAR.orig").is_file():
        return folder / "POSCAR.orig", "orig"
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nshards", type=int, default=24)
    ap.add_argument("--apply", action="store_true", help="write the shards (default: dry run, print the plan)")
    a = ap.parse_args()
    idx = pd.read_csv(STORE / "index.csv")
    frames, skipped = [], []
    for row in idx.itertuples():
        folder = STORE / "structures" / row.folder
        path, how = start_geometry(folder)
        if path is None:
            skipped.append(row.folder)
            continue
        at = read(str(path), format="vasp")
        at.info.update(id=row.folder, mp_id=row.mp_id, chemsys=row.chemsys, start=how,
                       relax_converged=str(row.relax_converged))
        frames.append(at)
    cost = lambda at: len(at) + 10
    bins = [[0, i, []] for i in range(a.nshards)]
    for at in sorted(frames, key=cost, reverse=True):
        b = min(bins)
        b[0] += cost(at)
        b[2].append(at)
    starts = pd.Series([f.info["start"] for f in frames]).value_counts().to_dict()
    print(f"{len(frames)} structures, {sum(len(f) for f in frames)} atoms, skipped {len(skipped)} {skipped[:5]}")
    print(f"start geometry: {starts}")
    print(f"shard cost min/max: {min(b[0] for b in bins)} / {max(b[0] for b in bins)}")
    if not a.apply:
        print("dry run; --apply writes", OUT / "shards")
        return
    (OUT / "shards").mkdir(parents=True, exist_ok=True)
    man = []
    for c, i, ats in bins:
        name = f"s{i:02d}"
        write(str(OUT / "shards" / f"{name}.extxyz"), ats, format="extxyz")
        man.append(dict(shard=name, n=len(ats), atoms=sum(len(x) for x in ats), cost=c))
    json.dump(dict(n_structures=len(frames), skipped=skipped, start=starts, shards=man),
              open(OUT / "shards" / "manifest.json", "w"), indent=1)
    print("wrote", len(man), "shards to", OUT / "shards")


if __name__ == "__main__":
    main()
