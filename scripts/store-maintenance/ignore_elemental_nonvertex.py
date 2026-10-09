# =============================================================================
# ignore_elemental_nonvertex.py -- add five amorphous elemental cells to the
# reference store's ignored.json (D159, 2026-10-05)
#
# WHAT THIS DOES
#   Five 100-atom amorphous cells (1 Al, 4 Zn) have no DFT energy, and because
#   an element belongs to every system containing it, they stop the store from
#   building a hull for all 18 Al and all 18 Zn ternaries of RE-magnets-CHGNet.
#   A pure-element phase above the elemental ground state can never be a hull
#   corner, so they are added to the ignore list. For each store this script:
#     1. refuses unless a lower-energy phase of the same element already has a
#        DFT energy in that store's index.csv (the condition that makes the
#        ignore exact),
#     2. copies ignored.json to ignored.json.bak-2026-10-05,
#     3. adds the five entries, updates `_count`, and records the rule used,
#     4. writes through a temporary file so a reader never sees half a file.
#   Nothing is deleted, no job is submitted, no energy is changed.
#
# INPUTS   <store>/ignored.json, <store>/index.csv, <store>/mp-cache
# OUTPUT   <store>/ignored.json (rewritten), <store>/ignored.json.bak-2026-10-05
#
# RUN      python ignore_elemental_nonvertex.py            # dry run, prints only
#          python ignore_elemental_nonvertex.py --apply
# UNDO     cp <store>/ignored.json.bak-2026-10-05 <store>/ignored.json
# =============================================================================
import csv
import json
import os
import shutil
import sys
from pathlib import Path

STORES = [Path("/projects/mmi/cspflow-shared/store"), Path("/scratch/oridwan/mp-reference")]
FIVE = ["mp-1244953", "mp-1244987", "mp-1245093", "mp-1245184", "mp-1245266"]
MP_HULL = {"mp-1244953": 0.0957, "mp-1244987": 0.0584, "mp-1245093": 0.0551,
           "mp-1245184": 0.0489, "mp-1245266": 0.0523}       # eV/atom, from mp-cache
REASON = ("elemental phase that is not the lowest: an element's hull corner is its "
          "single lowest-energy phase, so this cell cannot be a vertex of any hull "
          "(D159). Below the 0.1 eV/atom rule, ignored on this argument instead.")
RULE_KEY = "_elemental_rule_2026-10-05"
RULE = ("Five amorphous 100-atom elemental cells (mp-1244953 Al; mp-1244987, "
        "mp-1245093, mp-1245184, mp-1245266 Zn) are ignored although MP puts them "
        "under 0.1 eV/atom: a pure-element phase above that element's lowest phase "
        "can never be a hull vertex. Each blocked all 18 Al / all 18 Zn ternaries "
        "of RE-magnets-CHGNet. Measured: three sibling amorphous Al cells sit "
        "82-93 meV/atom above fcc Al at our settings; the Zn cells are 22-25 "
        "(MatterSim) and 49-58 (MP) above crystalline Zn, not measured by us. "
        "Decided by Ridwan 2026-10-05. See DECISIONS.md D159.")
apply = "--apply" in sys.argv

for store in STORES:
    rows = {r["mp_id"]: r for r in csv.DictReader((store / "index.csv").open())}
    path = store / "ignored.json"
    doc = json.loads(path.read_text())
    ignored = doc["ignored"]
    print(f"\n{store}: {len(ignored)} ignored now")
    for mid in FIVE:
        row = rows[mid]
        # the condition that makes ignoring exact: a finished phase of the same
        # element exists in this store
        finished = [float(r["e_per_atom_eV"]) for r in rows.values()
                    if r["chemsys"] == row["chemsys"] and r["e_per_atom_eV"]]
        if not finished:
            sys.exit(f"REFUSING: {store} has no finished {row['chemsys']} phase")
        if row["e_per_atom_eV"]:
            sys.exit(f"REFUSING: {mid} already has a DFT energy; nothing to ignore")
        if mid in ignored:
            print(f"  {mid} already ignored")
            continue
        state = row["fail_reason"] or "never submitted (relax todo, static todo)"
        ignored[mid] = {"folder": row["folder"], "formula": row["formula"],
                        "chemsys": row["chemsys"], "n_atoms": int(row["n_atoms"]),
                        "mp_e_above_hull": MP_HULL[mid], "state_when_ignored": state,
                        "reason": REASON}
        print(f"  + {mid} {row['formula']:<3} lowest finished {row['chemsys']} = "
              f"{min(finished):.4f} eV/atom | {state}")
    doc[RULE_KEY] = RULE
    doc["_count"] = len(ignored)
    # keep the entry dict last, as in the original file
    doc["ignored"] = doc.pop("ignored")
    if not apply:
        print(f"  dry run: would write {len(ignored)} entries")
        continue
    backup = store / "ignored.json.bak-2026-10-05"
    if not backup.exists():
        shutil.copy2(path, backup)
    tmp = store / "ignored.json.tmp"
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    shutil.copymode(path, tmp)
    os.replace(tmp, path)
    print(f"  wrote {path} ({len(ignored)} entries); backup {backup.name}")
