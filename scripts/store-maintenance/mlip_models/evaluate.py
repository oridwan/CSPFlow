"""Which MLIP agrees best with our DFT, where? (D184)  Reads mlip_models/ehull.csv (refhull.py --table) and
energies.csv; writes mlip_models/evaluation.json and prints the tables.

Every comparison uses, per chemical system, the SAME phases for DFT and every model (refhull.table), so a
difference is the model's, not the entry set's. Truth = our DFT store (PBE, frozen 4f for R: Ce_3, Gd_3, ...).
Ce caveat: Ce in Ce-Fe/Co compounds is mixed-valent (4f partly itinerant), which Ce_3 cannot describe; the
R1C2 benchmark found every MLIP AND MP disagree with our Ce-Fe hull (CeFe2 0.17 eV/atom above it), so a Ce
"error" here measures our Ce_3 reference as much as the model.

Groups: all; arity; per rare earth (each R, all its systems); R-Fe; R-Fe-X (X = B, C, N); R-Co; Fe-X;
RTDerive = every phase in the R-Fe-{B,C,N} systems of Nd Y La Pr Sm Tb Dy Ce Gd; RTDerive 7R / R-Fe 7R = the same
without Ce and Gd (the 7 R of RTDerive Step 8).

Metrics vs DFT (meV/atom): E_hull MAE / median / bias, and MAE on near-hull phases (DFT E_hull <= 100); formation-
energy MAE / bias; F1 for E_hull <= 60 meV/atom (the cspflow selection threshold); hull-vertex recall (DFT vertices
within 10 meV/atom of the model hull); median within-system Spearman of E_hull (systems with >= 5 own phases; the
Spearman of formation energy is ~1 for every model because composition dominates it); polymorph order = share of
same-formula pairs (|dE_DFT| >= 5 meV/atom) that the model orders like DFT (the Step-7 task: rank structures of one
formula); converged and space-group-changed fractions; GPU time relative to MatterSim-1M on the same jobs (paired).
"""
import json, os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

STORE = Path(os.environ.get("CSPFLOW_STORE", "/scratch/oridwan/mp-reference"))
D = STORE / "mlip_models"
MODELS = ["mattersim-1m", "mattersim-5m", "mattersim-5m-ft", "mace-mpa-0", "sevennet-mf-ompa", "uma-s",
          "grace-3l-oam-l", "esen-30m-oam", "mace-soyo-oam"]
RE = ["Sc", "Y", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]
RTD_R = ["Nd", "Y", "La", "Pr", "Sm", "Tb", "Dy", "Ce", "Gd"]
THR, VERT = 0.060, 0.010


def groups(cs: str):
    el = set(cs.split("-"))
    R = [e for e in el if e in RE]
    out = ["all", f"arity {len(el)}"] + ([] if el & {"Ce", "Gd"} else ["all w/o Ce,Gd"])
    out += [f"R={r}" for r in R]
    if len(R) == 1:
        rest = el - set(R)
        if rest == {"Fe"}:
            out.append("R-Fe")
        if "Fe" in rest and len(rest) == 2 and rest & {"B", "C", "N"}:
            out.append("R-Fe-X")
        if rest == {"Co"}:
            out.append("R-Co")
        if R[0] in RTD_R and el <= {R[0], "Fe", "B", "C", "N"} and len(el) > 1 and len(el - {R[0], "Fe"}) <= 1:
            out.append("RTDerive")
            if R[0] not in ("Ce", "Gd"):
                out.append("RTDerive 7R")
                if rest == {"Fe"}:
                    out.append("R-Fe 7R")
    elif not R and "Fe" in el and el & {"B", "C", "N"} and len(el) == 2:
        out.append("Fe-X")
    return out


def metrics(g: pd.DataFrame, m: str) -> dict:
    t, p = g["e_hull_dft"], g[f"e_hull_{m}"]
    ft, fp = g["e_form_dft"], g[f"e_form_{m}"]
    err = 1000 * (p - t)
    near = t <= 0.100
    pos, pp = t <= THR, p <= THR
    tp = int((pos & pp).sum())
    prec = tp / max(int(pp.sum()), 1); rec = tp / max(int(pos.sum()), 1)
    rho = []
    for _, s in g.groupby("chemsys"):
        if len(s) >= 5 and s["e_hull_dft"].nunique() > 2:
            rho.append(spearmanr(s["e_hull_dft"], s[f"e_hull_{m}"]).statistic)
    ok = tot = 0
    for _, s in g.groupby(["chemsys", "formula"]):
        if len(s) < 2:
            continue
        a, b = s["e_form_dft"].to_numpy(), s[f"e_form_{m}"].to_numpy()
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                if abs(a[i] - a[j]) >= 0.005:
                    tot += 1; ok += (a[i] - a[j]) * (b[i] - b[j]) > 0
    vert = t <= 1e-6
    return dict(n=len(g), hull_mae=float(err.abs().mean()), hull_medae=float(err.abs().median()),
                hull_bias=float(err.mean()), n_near=int(near.sum()),
                hull_mae_near=float(err[near].abs().mean()) if near.any() else None,
                form_mae=1000 * float((fp - ft).abs().mean()), form_bias=1000 * float((fp - ft).mean()),
                f1=2 * prec * rec / max(prec + rec, 1e-9), precision=prec, recall=rec,
                vertex_recall=float((p[vert] <= VERT).mean()) if vert.any() else None,
                rho_within=float(np.nanmedian(rho)) if rho else None, n_systems_rho=len(rho),
                polymorph_order=ok / tot if tot else None, n_polymorph_pairs=tot)


def main():
    eh = pd.read_csv(D / "ehull.csv")
    w = eh.pivot_table(index=["id", "chemsys", "formula"], columns="source", values=["e_hull", "e_form"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index().dropna()
    en = pd.read_csv(D / "energies.csv")
    res = {"n_phases": int(len(w)), "groups": {}, "models": {}}
    rows = []
    for gname in sorted({x for cs in w.chemsys.unique() for x in groups(cs)},
                        key=lambda s: (s != "all", not s.startswith("arity"), s)):
        g = w[[gname in groups(cs) for cs in w.chemsys]]
        if not len(g):
            continue
        res["groups"][gname] = {m: metrics(g, m) for m in MODELS}
        for m in MODELS:
            rows.append(dict(group=gname, model=m, **res["groups"][gname][m]))
    # cost, paired with MatterSim-1M per shard (same job, same GPU)
    ref = en[en.model == "mattersim-1m"].groupby("shard").wall_s.sum()
    for m in MODELS:
        e = en[en.model == m]
        ok = e[e.error.isna()]
        ratio = (e.groupby("shard").wall_s.sum() / ref).dropna()
        res["models"][m] = dict(done=int(len(e)), errors=int(e.error.notna().sum()),
                                converged=float(ok.converged.mean()), spg_changed=float((ok.spg != ok.spg0).mean()),
                                gpu_h=float(e.wall_s.sum() / 3600), time_vs_1m_median=float(ratio.median()),
                                time_vs_1m_range=[float(ratio.min()), float(ratio.max())],
                                ms_per_call_median=float(ok.ms_per_call.median()))
    json.dump(res, open(D / "evaluation.json", "w"), indent=1)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    for col in ["hull_mae", "hull_medae", "hull_mae_near", "hull_bias", "form_mae", "f1", "vertex_recall", "rho_within",
                "polymorph_order"]:
        print(f"\n== {col}")
        print(t.pivot(index="group", columns="model", values=col)[MODELS].round(3 if col in ("f1", "rho_within", "vertex_recall", "polymorph_order") else 1)
              .assign(n=t.groupby("group")["n_near" if col == "hull_mae_near" else "n_polymorph_pairs" if col ==
                      "polymorph_order" else "n"].first()).to_string())
    print("\n== cost and robustness")
    print(pd.DataFrame(res["models"]).T.to_string())


if __name__ == "__main__":
    main()
