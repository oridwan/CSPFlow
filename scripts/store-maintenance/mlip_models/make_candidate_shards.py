"""Cut every TRUSTED campaign candidate into shards for the candidate MLIP benchmark (D185).

WHY. D184 relaxed the 4,086 store phases (known MP structures) with 9 MLIPs; on those the six newer models are
0.3-1 meV/atom apart -- statistically resolved, practically equal. cspflow screens HYPOTHETICAL structures, where
models differ more (R1C2 benchmark). Our campaigns hold ~16,800 hypothetical structures with trusted DFT energies
at the store's settings: the test set that can choose the one model cspflow uses.

WHICH STRUCTURES. Exactly the portal's trust rule (imported from campaign-portal/portal/build_master.py, so this
set IS the published one): last relax and static converged, stored energy is the static, |relax->static| <= 30
meV/atom, 9 <= V/atom <= 30 A^3. RE-magnets-CHGNet uses analysis/candidates_clean.csv flags (the same rule).
Untrusted energies are left out: an energy we do not believe cannot score a model.

START GEOMETRY. <dft_dir>/CONTCAR, our DFT-relaxed cell -- the same rule as the reference phases (D184), so a
candidate and its hull's vertices are relaxed by the model from the same kind of start (one protocol, one scale).
Composition is checked against the campaign's species table; a mismatch is skipped and reported.

Inputs : campaign databases via portal.build_master (read-only), <dft_dir>/CONTCAR
Outputs: $CSPFLOW_STORE/mlip_models/candidates/shards/cNN.extxyz (+ manifest.json), one frame per candidate with
         info: id ("<campaign>:<sid>"), campaign, sid, chemsys, e_dft_per_atom (eV/atom, our DFT static), start
Run    : ~/miniconda3/envs/cspflow/bin/python make_candidate_shards.py --nshards 48            (dry run)
         ~/miniconda3/envs/cspflow/bin/python make_candidate_shards.py --nshards 48 --apply
         ... --smoke --apply     writes candidates/shards/smoke.extxyz (8 structures spanning campaigns, Ce, Gd,
                                 the largest cell) instead
"""
import argparse, json, os, sys
from collections import Counter
from pathlib import Path

from ase.io import read, write

sys.path.insert(0, "/projects/mmi/Ridwan/campaign-portal")
from portal import build_master as bm  # noqa: E402  (read-only loaders + the trust rule)

STORE = Path(os.environ.get("CSPFLOW_STORE", "/scratch/oridwan/mp-reference"))
OUT = STORE / "mlip_models" / "candidates" / "shards"


def load_trusted():
    frames = [bm.load_campaign()] + [bm.load_other_campaign(n) for n in bm.CAMPAIGNS]
    import pandas as pd
    df = pd.concat(frames, ignore_index=True)
    df["key"] = df.apply(lambda r: f"{r.campaign}:{r.id}", axis=1)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nshards", type=int, default=48)
    ap.add_argument("--apply", action="store_true", help="write the shards (default: dry run)")
    ap.add_argument("--smoke", action="store_true", help="write only smoke.extxyz (8 structures)")
    a = ap.parse_args()

    df = load_trusted()
    print("dft_done per campaign:", df.groupby("campaign").size().to_dict())
    tr = df[df.trusted]
    print("trusted per campaign: ", tr.groupby("campaign").size().to_dict(), "total", len(tr))

    frames, bad = [], Counter()
    for r in tr.itertuples():
        p = Path(str(r.dft_dir)) / "CONTCAR"
        if not r.dft_dir or not p.is_file() or not p.stat().st_size:
            bad["no_contcar"] += 1
            continue
        at = read(str(p), format="vasp")
        if dict(Counter(at.get_chemical_symbols())) != {k: int(v) for k, v in r.counts.items()}:
            bad["composition_mismatch"] += 1
            continue
        at.info.update(id=r.key, campaign=r.campaign, sid=int(r.id), chemsys=r.chemsys,
                       e_dft_per_atom=float(r.energy) / len(at), start="dft_contcar")
        frames.append(at)
    print(f"{len(frames)} frames, {sum(len(f) for f in frames)} atoms; skipped {dict(bad)}")

    if a.smoke:
        pick, seen = [], set()
        for want in ("Ce", "Gd"):
            f = next(f for f in frames if want in f.get_chemical_symbols() and f.info["id"] not in seen)
            pick.append(f); seen.add(f.info["id"])
        for camp in sorted({f.info["campaign"] for f in frames}):
            f = next(f for f in frames if f.info["campaign"] == camp and f.info["id"] not in seen)
            pick.append(f); seen.add(f.info["id"])
        big = max(frames, key=len)
        if big.info["id"] not in seen:
            pick.append(big)
        print("smoke:", [(f.info["id"], f.get_chemical_formula(), len(f)) for f in pick])
        if a.apply:
            OUT.mkdir(parents=True, exist_ok=True)
            write(str(OUT / "smoke.extxyz"), pick, format="extxyz")
            print("wrote", OUT / "smoke.extxyz")
        return

    cost = lambda at: len(at) + 10       # model-call overhead dominates small cells on a GPU (D184)
    bins = [[0, i, []] for i in range(a.nshards)]
    for at in sorted(frames, key=cost, reverse=True):
        b = min(bins)
        b[0] += cost(at); b[2].append(at)
    print(f"shard cost min/max: {min(b[0] for b in bins)} / {max(b[0] for b in bins)}"
          f"  (D184 store shards: ~4,600 per ~2.8 GPU-h for 9 models)")
    if not a.apply:
        print("dry run; --apply writes", OUT)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    man = []
    for c, i, ats in bins:
        name = f"c{i:02d}"
        write(str(OUT / f"{name}.extxyz"), ats, format="extxyz")
        man.append(dict(shard=name, n=len(ats), atoms=sum(len(x) for x in ats), cost=c))
    json.dump(dict(n_structures=len(frames), skipped=dict(bad),
                   per_campaign=Counter(f.info["campaign"] for f in frames), shards=man),
              open(OUT / "manifest.json", "w"), indent=1)
    print("wrote", len(man), "shards to", OUT)


if __name__ == "__main__":
    main()
