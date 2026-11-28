#!/bin/bash
#SBATCH --job-name=refmlip
#SBATCH --partition=GPU
#SBATCH --gres=gpu:1
#SBATCH --exclude=str-gpu[4-5,10,15-20,32-33]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/oridwan/mp-reference/mlip_models/logs/%x_%A_%a.out
# All-MLIP rebuild of the reference store (D184): ONE array task = ONE shard through ALL 9 models on the SAME GPU.
# GPU policy (R1C2 benchmark): A100 / L40S / H100 / H200 only. A40 slow; V100/Titan V and B6000 lack kernels for
# some envs (cuEquivariance for MACE-SOYO; no sm_120 in the cu126/cu121 wheels). GPU partition only, so the
# Nebula_GPU queue stays free for other work. Resumable: rerunning skips finished structures.
#   sbatch --array=0-23%12 run_shard.sbatch                 production (shards/sNN.extxyz -> raw/sNN/<model>.jsonl)
#   sbatch --array=0 run_shard.sbatch smoke                 smoke test (shards/smoke.extxyz -> raw/smoke/)
set -u
unset LD_LIBRARY_PATH PYTHONPATH          # the login env carries julia/miniconda libs; the mlip envs bring their own
export PYTHONNOUSERSITE=1 TF_CPP_MIN_LOG_LEVEL=2 SLURM_EXPORT_ENV=ALL
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
D=/scratch/oridwan/mp-reference/mlip_models
S=/projects/mmi/Ridwan/cspflow/scripts/store-maintenance/mlip_models
NAME=${1:-$(printf "s%02d" "$SLURM_ARRAY_TASK_ID")}
SHARD=$D/shards/$NAME.extxyz
OUT=$D/raw/$NAME; mkdir -p "$OUT"

GPU=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1)
echo "$(date '+%F %T') job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-} host $(hostname) gpu [$GPU] shard $NAME" | tee -a "$D/jobs.txt"
case "$GPU" in
  *A100*|*L40S*|*H100*|*H200*) ;;
  *) echo "GPU not allowed: $GPU"; exit 3 ;;
esac

MODELS=(mattersim-1m mattersim-5m mace-soyo-oam grace-3l-oam-l mace-mpa-0 uma-s sevennet-mf-ompa esen-30m-oam
        mattersim-5m-ft)
for m in "${MODELS[@]}"; do
  PY=$(/projects/mmi/Ridwan/mlip/bin/mlip-python "$m")
  echo "=== $(date '+%F %T') $m"
  if [ "$m" = mace-soyo-oam ]; then
    source /usr/share/Modules/init/bash; module load gcc/13.2.0 cuda/12.8
    if ! "$PY" -I "$S/soyo_export.py" --shard "$SHARD" >> "$OUT/soyo_export.log" 2>&1; then
      echo "MACE-SOYO export FAILED on [$GPU]; skipping"; module purge; continue
    fi
    module purge
    # the AOTI .so needs GLIBCXX_3.4.30 (gcc >= 13); /lib64/libstdc++ is older. The R1C2 jobs got it by accident
    # from an inherited LD_LIBRARY_PATH (miniconda3/lib); here it is explicit, and only for this model.
    export LD_LIBRARY_PATH=/apps/pkg/gcc/13.2.0/lib64
  fi
  "$PY" -I "$S/relax_shard.py" --model "$m" --shard "$SHARD" --out "$OUT/$m.jsonl" \
        >> "$OUT/$m.log" 2>&1 || echo "FAILED $m (see $OUT/$m.log)"
  unset LD_LIBRARY_PATH
  grep -c '"type": "result"' "$OUT/$m.jsonl" 2>/dev/null | sed "s/^/    results so far: /"
done
echo "$(date '+%F %T') done"
