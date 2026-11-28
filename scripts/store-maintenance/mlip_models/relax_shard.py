"""Relax every structure of one shard with ONE model; run with that model's env python (bin/mlip-python <model>).

All-MLIP rebuild of the reference store (D184). Copied from the R1C2 benchmark driver
(magnet_shuo/npj_magnet_revision/R1C2_mlip_benchmark/scripts/relax_shard.py), whose GPU and CPU code paths were
checked for all 9 models (<= 0.001 meV/atom GPU vs CPU) and whose Fig. 1 relaxations of 384 MP phases are the
cross-check for this run. Changes: step cap 500 -> 1000 (a reference phase that stops early raises the hull for
every candidate; the benchmark had 91-99 % converged at 500), the store's id/mp_id/start written per record.

Protocol: FIRE + ExpCellFilter (cell + positions), fmax 0.01 eV/A, <= 1000 steps, float32 for every model
(float32 vs float64 MACE energies differ by ~1e-5 eV/atom), no symmetry constraint (the final space group is
measured afterwards by collect.py, from the final structure written here).

Output: one JSON line per structure, appended as soon as it finishes, so a rerun resumes where it stopped.
"""
import argparse, json, os, socket, subprocess, sys, time, traceback, warnings
import importlib.util
warnings.filterwarnings("ignore")

import numpy as np
from ase.io import read
from ase.optimize import FIRE
from ase.filters import ExpCellFilter

spec = importlib.util.spec_from_file_location("mlip_calc", "/projects/mmi/Ridwan/mlip/mlip_calc.py")
mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)


def versions():
    import importlib.metadata as md
    out = {}
    for p in ["ase", "torch", "e3nn", "mattersim", "mace-torch", "sevenn", "fairchem-core", "tensorflow",
              "tensorpotential", "mace-soyo", "MACE-SOYO", "cuequivariance-torch", "numpy"]:
        try:
            out[p] = md.version(p)
        except Exception:
            pass
    return out


def gpu_info():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        return q[0] if q else "none"
    except Exception as e:
        return f"nvidia-smi failed: {e}"


class Timed:
    """Wrap calc.calculate to count and time every model evaluation."""
    def __init__(self, calc):
        self.calc, self.n, self.t, self.on = calc, 0, 0.0, True
        self._orig = calc.calculate
        calc.calculate = self.calculate

    def calculate(self, *a, **k):
        t0 = time.perf_counter()
        r = self._orig(*a, **k)
        if self.on:
            self.n += 1; self.t += time.perf_counter() - t0
        return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fmax", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="only the first N structures (testing)")
    a = ap.parse_args()

    frames = read(a.shard, index=":")
    if a.limit:
        frames = frames[:a.limit]
    done = set()
    if os.path.isfile(a.out):
        for line in open(a.out):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut by a killed job; that structure is redone
            if d.get("type") == "result":
                done.add(d["id"])
    if all(f.info["id"] in done for f in frames):
        print(f"{a.model}: all {len(frames)} done")
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out = open(a.out, "a", buffering=1)

    if a.device.startswith("cuda"):
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("torch.cuda.is_available() is False in this env (driver too old for its CUDA?)")
        except ImportError:
            pass  # TensorFlow env (GRACE)
    t0 = time.perf_counter()
    calc = mc.get_calc(a.model, device=a.device, dtype="float32")
    setup_s = time.perf_counter() - t0
    timer = Timed(calc)
    w = frames[0].copy(); w.calc = calc; timer.on = False
    t1 = time.perf_counter()
    for i in range(a.warmup):
        w.rattle(1e-4, seed=i); w.get_potential_energy(); w.get_forces(); w.get_stress()
    warm_s = time.perf_counter() - t1
    timer.on = True
    out.write(json.dumps(dict(type="header", model=a.model, info=calc.mlip_info, host=socket.gethostname(),
                              gpu=gpu_info(), versions=versions(), setup_s=round(setup_s, 3),
                              warmup_s=round(warm_s, 3), shard=os.path.abspath(a.shard), n_shard=len(frames),
                              n_already_done=len(done), fmax=a.fmax, steps=a.steps,
                              slurm_job=os.environ.get("SLURM_JOB_ID"), start=time.strftime("%F %T"))) + "\n")

    n_new = 0
    for at in frames:
        sid = at.info["id"]
        if sid in done:
            continue
        rec = dict(type="result", id=sid, mp_id=at.info.get("mp_id"), start=at.info.get("start"), natoms=len(at))
        n0, tc0 = timer.n, timer.t
        tw = time.perf_counter()
        try:
            at.calc = calc
            v0 = at.get_volume()
            opt = FIRE(ExpCellFilter(at), logfile=None)
            conv = bool(opt.run(fmax=a.fmax, steps=a.steps))
            e = float(at.get_potential_energy())
            f = at.get_forces()
            rec.update(e_total=e, e_per_atom=e / len(at), nsteps=int(opt.nsteps), converged=conv,
                       fmax_final=float(np.sqrt((f ** 2).sum(1)).max()), vol0=v0, vol=at.get_volume(),
                       cell=at.cell.array.round(6).tolist(), positions=at.positions.round(6).tolist(),
                       numbers=at.numbers.tolist())
        except Exception as ex:
            rec.update(error=f"{type(ex).__name__}: {ex}", trace=traceback.format_exc()[-1500:])
        ncalls, tcalc = timer.n - n0, timer.t - tc0
        rec.update(n_calls=ncalls, calc_s=round(tcalc, 4), wall_s=round(time.perf_counter() - tw, 4),
                   ms_per_call=round(1000 * tcalc / ncalls, 3) if ncalls else None)
        out.write(json.dumps(rec) + "\n")
        n_new += 1
    out.write(json.dumps(dict(type="footer", model=a.model, n_new=n_new, end=time.strftime("%F %T"))) + "\n")


if __name__ == "__main__":
    main()
