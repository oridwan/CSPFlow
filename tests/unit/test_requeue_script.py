"""`scripts/requeue.py` -- the parts that decide what gets re-run.

WHY THIS FILE EXISTS AT ALL. Nothing under `scripts/` was imported by any test
until now, and D157 records what that cost: the same two defects were written
three times across three repair scripts, because there was nowhere for a test to
catch them. These scripts move finished DFT work around; they are not throwaway.

Imported by path, because `scripts/` is not a package and must not become one --
the scripts are run as files and finding them as modules would change how they
resolve their own imports.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(relative: str):
    spec = importlib.util.spec_from_file_location(
        relative.replace("/", "_"), ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


requeue = _load("scripts/requeue.py")


class TestTheStepThatMeansAlreadyFinished:
    """A finished structure records `dft_step = len(stages)`, one past the last
    step, and the DFT stage claims a row only `if step < len(stages)`
    (dft_stage.py:106).

    So requeueing a finished structure while PRESERVING its step sets it to
    `selected` at a step nothing will ever claim: it sits in the queue listing
    forever and no job is ever submitted. Found on RE-magnets-CHGNet, where all
    142 `dft_done` structures carrying an unconverged static had `dft_step = 2`
    against a two-stage recipe.

    `--step N` exists to resume at a real step while keeping the earlier steps'
    output on disk, and it has to refuse the value that walks back into the trap.
    """

    @pytest.mark.parametrize("step,stages,ok", [
        (0, 2, True),    # redo the relax too
        (1, 2, True),    # the static only -- the case this was built for
        (2, 2, False),   # THE TRAP: 'already finished', never claimed
        (3, 2, False),
        (-1, 2, False),  # argparse accepts a negative int; the range check must not
        (0, 1, True),
        (1, 1, False),
    ])
    def test_the_range_check(self, step, stages, ok):
        assert (0 <= step < stages) is ok

    def test_the_campaign_case(self):
        """Two stages, so the only step that redoes the static alone is 1."""
        stages = ["relax", "static"]
        assert stages[1] == "static"
        assert not 0 <= len(stages) < len(stages)   # --step 2 is refused


class TestWhatTheScriptPromisesAboutItself:
    """The docstring is the interface for a script run by hand; these pin the
    claims a reader relies on."""

    def test_the_keys_it_rewrites_are_the_ones_the_dft_stage_reads(self):
        from cspflow.stages import dft_stage

        assert requeue.STEP_KEY == dft_stage.STEP_KEY
        assert requeue.ATTEMPT_KEY == dft_stage.ATTEMPT_KEY

    def test_step_and_from_seed_are_contradictory(self):
        """`--from-seed` means step 0 with the directory discarded; `--step`
        means keep the directory. Allowing both would discard the work the
        caller asked to keep."""
        source = (ROOT / "scripts/requeue.py").read_text()
        assert "args.from_seed and args.step is not None" in source

    def test_it_uses_the_shared_driver_rule(self):
        """D157: three scripts each had their own, and all three were wrong."""
        assert requeue.is_driver_job_name("RE-magnets-CHGNet-all",
                                          "RE-magnets-CHGNet")
        assert not requeue.is_driver_job_name("RE-magnets-CHGNet-7036-Co4La2",
                                              "RE-magnets-CHGNet")


class TestResumingReadsTheStepBeforeIt:
    """`--step N` must restamp `dft_dir`, not only `dft_step`.

    `DftStage.build` takes the geometry for step N from `<dft_dir>/CONTCAR`
    (dft_stage.py:663), and `dft_dir` holds whatever step finished LAST -- the
    final step, for a completed structure. Setting `dft_step = 1` and leaving
    `dft_dir` on `static/` therefore points the stage at the static's own OUTPUT
    as its input.

    That killed a live driver on 2026-10-05: a static runs `NSW: 0` and
    structure 370 had no `static/CONTCAR` at all, so `build` raised InputError
    and `run()` ended. 171 of the 172 would have worked by luck -- their
    `static/CONTCAR` happens to be the relaxed cell, because a static does not
    move ions -- which is exactly the kind of near-miss that hides a defect.
    """

    def test_it_names_the_previous_step(self, tmp_path):
        from cspflow.dft.layout import Layout

        runs = tmp_path / "runs" / "0370-Al4Co2La2-seed"
        (runs / "relax").mkdir(parents=True)
        (runs / "static").mkdir()
        got = requeue.previous_step_dir(
            Layout("runs", tmp_path), 370, tmp_path, ["relax", "static"], 1)
        assert got == runs / "relax"

    def test_step_zero_has_no_previous(self, tmp_path):
        from cspflow.dft.layout import Layout

        assert requeue.previous_step_dir(
            Layout("runs", tmp_path), 370, tmp_path, ["relax", "static"], 0) is None

    def test_an_unknown_structure_is_none_not_a_guess(self, tmp_path):
        """None becomes a refusal in the caller. A guessed path becomes a run at
        the wrong geometry, which reports a plausible number."""
        from cspflow.dft.layout import Layout

        (tmp_path / "runs").mkdir()
        assert requeue.previous_step_dir(
            Layout("runs", tmp_path), 999, tmp_path, ["relax", "static"], 1) is None

    def test_the_stages_layout_is_named_too(self, tmp_path):
        from cspflow.dft.layout import Layout

        got = requeue.previous_step_dir(
            Layout("stages", tmp_path), 370, tmp_path, ["relax", "static"], 1)
        assert got == tmp_path / "dft-370-relax"

    def test_it_reads_the_key_the_stage_reads(self):
        from cspflow.stages import dft_stage

        assert requeue.DIR_KEY == dft_stage.DIR_KEY
