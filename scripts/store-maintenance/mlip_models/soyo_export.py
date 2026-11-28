"""Export MACE-SOYO-OAM (.pth) to an AOTI package (.pt2) for THIS job's GPU type, once; run in envs/mlip-soyo.

MACE-SOYO runs only from an AOTI package compiled on the GPU type it will run on. The package is cached as
models/soyo/mace_soyo_oam_<GPU name>.pt2 (the name mlip_calc.get_calc looks for). Written to a temporary name and
renamed atomically, so two jobs on the same GPU type cannot leave a half-written file. Export time is setup cost
(not part of the per-structure timing) and is appended to models/soyo/export_log.jsonl.

  $(bin/mlip-python mace-soyo-oam) -I soyo_export.py --shard <shard.extxyz>
"""
import argparse, json, os, socket, subprocess, sys, time

import torch
from ase.io import read, write

MODELS = "/projects/mmi/Ridwan/mlip/models/soyo"
CKPT = f"{MODELS}/mace_soyo_oam.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, help="a realistic structure is taken from here as export example")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA not available: MACE-SOYO export needs the target GPU")
    gpu = torch.cuda.get_device_name(0).replace(" ", "_")
    pt2 = f"{MODELS}/mace_soyo_oam_{gpu}.pt2"
    if os.path.isfile(pt2):
        print(f"exists: {pt2}")
        return
    frames = read(a.shard, index=":")
    ex = max((f for f in frames if len(f) <= 40), key=len)  # a realistic multi-element cell
    jid = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    exfile = f"{MODELS}/export_example_{jid}.extxyz"
    # torch.aoti_compile_and_package requires the name to END in .pt2 ("x.pt2.tmp123" fails after tracing, 2026-11-25)
    tmp = f"{MODELS}/mace_soyo_oam_{gpu}.tmp{jid}.pt2"
    write(exfile, ex, format="extxyz")
    t0 = time.perf_counter()
    cmd = [sys.executable, "-I", "-m", "mace_soyo.export.AOTI_export", "--ckpt-path", CKPT, "--structure-file", exfile,
           "--output-path", tmp, "--device", "cuda:0", "--dtype", "float32", "--max-graphs", "20000"]
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    dt = time.perf_counter() - t0
    if r.returncode != 0 or not os.path.isfile(tmp):
        sys.exit(f"AOTI export failed (exit {r.returncode})")
    os.replace(tmp, pt2)
    with open(f"{MODELS}/export_log.jsonl", "a") as f:
        f.write(json.dumps(dict(gpu=gpu, host=socket.gethostname(), job=jid, seconds=round(dt, 1), pt2=pt2,
                                example=ex.get_chemical_formula(), torch=torch.__version__,
                                date=time.strftime("%F %T"))) + "\n")
    print(f"exported {pt2} in {dt:.0f} s")


if __name__ == "__main__":
    main()
