"""Per-model convex hulls from the reference store (D184). Importable by cspflow, RTDerive and anything else.

The store's one rule, applied to MLIPs: every energy on one hull comes from ONE source. A source is "dft" (our VASP
static, index.csv e_per_atom_eV) or one MLIP name (mlip_models/energies.csv, every store phase relaxed by that
model from the same start). A candidate relaxed with model M is scored against model M's hull, never against the
DFT hull or another model's.

  import importlib.util; spec = importlib.util.spec_from_file_location("refhull",
      "/projects/mmi/Ridwan/cspflow/scripts/store-maintenance/mlip_models/refhull.py")
  refhull = importlib.util.module_from_spec(spec); spec.loader.exec_module(refhull)
  pd_ = refhull.phase_diagram("Fe-Nd-B", "mace-soyo-oam")          # pymatgen PhaseDiagram
  refhull.e_above_hull("Fe-Nd-B", "mace-soyo-oam", "Nd2Fe14B", -7.91) # eV/atom, candidate on that model's scale

CLI:  python -I refhull.py Fe-Nd-B [--source mace-soyo-oam]          prints the hull of every source (or one)
      python -I refhull.py --table                                    writes mlip_models/ehull.csv (all phases,
                                                                      every source, common entry set per system)
"""
import argparse, itertools, os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

STORE = Path(os.environ.get("CSPFLOW_STORE", "/scratch/oridwan/mp-reference"))
D = STORE / "mlip_models"
MODELS = ["mattersim-1m", "mattersim-5m", "mattersim-5m-ft", "mace-mpa-0", "sevennet-mf-ompa", "uma-s",
          "grace-3l-oam-l", "esen-30m-oam", "mace-soyo-oam"]


@lru_cache(maxsize=None)
def energies(source: str) -> pd.DataFrame:
    """id, chemsys, formula, e_per_atom (eV/atom) for every usable phase of one source."""
    idx = pd.read_csv(STORE / "index.csv")
    if source == "dft":
        ok = idx[(idx.ready == True) & idx.e_per_atom_eV.notna()]  # noqa: E712
        return pd.DataFrame(dict(id=ok.folder, chemsys=ok.chemsys, formula=ok.formula, e_per_atom=ok.e_per_atom_eV))
    e = pd.read_csv(D / "energies.csv")
    e = e[(e.model == source) & e.error.isna() & e.e_per_atom.notna()]
    e = e.merge(idx[["folder", "formula"]], left_on="id", right_on="folder")
    return e[["id", "chemsys", "formula", "e_per_atom"]].reset_index(drop=True)


def subsystems(chemsys: str):
    el = sorted(chemsys.split("-"))
    return {"-".join(s) for k in range(1, len(el) + 1) for s in itertools.combinations(el, k)}


def entries(chemsys: str, source: str, ids=None):
    e = energies(source)
    e = e[e.chemsys.isin(subsystems(chemsys))]
    if ids is not None:
        e = e[e.id.isin(ids)]
    return [PDEntry(Composition(f), x * Composition(f).num_atoms, name=i) for i, f, x in zip(e.id, e.formula, e.e_per_atom)]


def phase_diagram(chemsys: str, source: str, ids=None) -> PhaseDiagram:
    ents = entries(chemsys, source, ids)
    missing = set(chemsys.split("-")) - {str(x.composition.elements[0]) for x in ents if len(x.composition) == 1}
    if missing:
        raise ValueError(f"{source}: no elemental reference for {sorted(missing)} in {chemsys}")
    return PhaseDiagram(ents)


def e_above_hull(chemsys: str, source: str, formula: str, e_per_atom: float) -> float:
    pd_ = phase_diagram(chemsys, source)
    c = Composition(formula)
    return pd_.get_e_above_hull(PDEntry(c, e_per_atom * c.num_atoms), allow_negative=True)


def table(sources):
    """E_hull and formation energy of every phase in its own chemical system, each source on the SAME entries:
    the phases of that system and its sub-systems that every source has."""
    have = {s: set(energies(s).id) for s in sources}
    common = set.intersection(*have.values())
    allcs = sorted(set(energies("dft").chemsys) | set().union(*(set(energies(s).chemsys) for s in sources)),
                   key=lambda c: (c.count("-"), c))
    csof = pd.read_csv(STORE / "index.csv").set_index("folder").chemsys.to_dict()
    rows = []
    for cs in allcs:
        sub = subsystems(cs)
        ids = {i for i in common if csof.get(i) in sub}
        own = {i for i in ids if csof.get(i) == cs}
        if not own:
            continue
        for s in sources:
            try:
                pd_ = phase_diagram(cs, s, ids)
            except ValueError:
                continue
            for e in pd_.all_entries:
                if e.name in own:
                    rows.append(dict(id=e.name, chemsys=cs, source=s, natoms_cell=e.composition.num_atoms,
                                     formula=e.composition.reduced_formula,
                                     e_form=pd_.get_form_energy_per_atom(e),
                                     e_hull=pd_.get_e_above_hull(e, allow_negative=True)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chemsys", nargs="?")
    ap.add_argument("--source", default=None)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        t = table(["dft"] + MODELS)
        t.to_csv(D / "ehull.csv", index=False)
        print(f"wrote {D / 'ehull.csv'}: {t.id.nunique()} phases x {t.source.nunique()} sources")
        return
    for s in ([a.source] if a.source else ["dft"] + MODELS):
        try:
            pd_ = phase_diagram(a.chemsys, s)
        except Exception as ex:
            print(f"== {s}: {ex}")
            continue
        st = sorted(pd_.stable_entries, key=lambda e: e.composition.reduced_formula)
        print(f"== {s}: {len(pd_.all_entries)} entries; stable: {', '.join(e.composition.reduced_formula for e in st)}")


if __name__ == "__main__":
    main()
