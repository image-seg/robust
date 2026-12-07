#!/usr/bin/env bash
# The paper's candidate pool for SAM-1, SAM-2.1 and SAM-3 (src/scripts/build_candidate_pool.py
# -> exp_res/pool_<model>/pool.csv.gz, per_box.csv.gz, rows.csv.gz): undef,
# head-select, grad 30 steps with and without multimask, BoN with centre noise
# with and without multimask, steering at L2.norm3 at every alpha with and
# without multimask. Each model needs its finished scan (exp_res/steer_scan_<model>:
# the steering vector). SAM-3 can use the conda env named by BREPS_SAM3_ENV.
#
# Models run one after the other; each model's images are split over the GPUs
# of GPUS, one process per GPU (shard_<i>/), merged on the CPU afterwards.
# A failing model does not stop the next.
#
#   GPUS="0 1 2 3 4 5 6 7" bash src/scripts/run_candidate_pool.sh
#   MODELS="SAM3" ...   only some models;  SMOKE=1 ...  2 images per half / subset, out dirs *_smoke
#   THREADS=4 ...       CPU threads per process (the mask features run on the CPU)
#   USE=mp ...          the mobile and the desktop annotations (default m: mobile only); the out
#                       dirs get TAG (default _mp), so the mobile pools are left alone
#   CS_DIR=datasets/critical_shifts ...   the model's attacks instead of the user annotations:
#                       <CS_DIR>/<model>/critical_shifts_all.json (sample_critical_shifts.py), TAG default _cs
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

ROOT=${ROOT:-datasets/BREPS_user_study}
CKPTS=${CKPTS:-checkpoints}
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
CKPT_SAM=${CKPT_SAM:-$CKPTS/SAM/sam_vit_b_01ec64.pth}
CKPT_SAM21=${CKPT_SAM21:-$CKPTS/SAM2.1/sam2.1_hiera_base_plus.pt}
CKPT_SAM3=${CKPT_SAM3-$CKPTS/SAM3/sam3.pt}
MODELS=${MODELS:-"SAM SAM2.1 SAM3"}
SITE=${SITE:-L2.norm3}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}
GPUS=${GPUS//,/ }                 # "0,1,2" or "0 1 2"
THREADS=${THREADS:-4}
SMOKE=${SMOKE:-0}
USE=${USE:-m}
CS_DIR=${CS_DIR:-}
if [ -n "$CS_DIR" ]; then TAG=${TAG-_cs}; else TAG=${TAG-$([ "$USE" = "m" ] && echo "" || echo "_$USE")}; fi
status=0

extra=()
suffix=""
if [ "$SMOKE" = "1" ]; then
    extra=(--limit_images 2)
    suffix="_smoke"
fi
read -r -a gpus <<< "$GPUS"
n=${#gpus[@]}

for model in $MODELS; do
    case "$model" in
        SAM)    ckpt=$CKPT_SAM ;;
        SAM2.1) ckpt=$CKPT_SAM21 ;;
        SAM3)   ckpt=$CKPT_SAM3 ;;
        *)      echo "unknown model $model"; status=1; continue ;;
    esac
    scan=exp_res/steer_scan_${model}${suffix}
    if [ ! -f "$scan/vectors.npz" ]; then echo "$model: no scan in $scan"; status=1; continue; fi
    cs=()
    if [ -n "$CS_DIR" ]; then
        js=$CS_DIR/$model/critical_shifts_all.json
        if [ ! -f "$js" ]; then echo "$model: no $js"; status=1; continue; fi
        cs=(--critical_shifts "$js")
    fi
    out=exp_res/pool_${model}${TAG}${suffix}
    mkdir -p "$out"
    echo "=== $model pool (--use $USE${CS_DIR:+, attacks of $CS_DIR}) on GPUs ${gpus[*]} -> $out $(date)"
    pids=()
    for i in "${!gpus[@]}"; do
        mkdir -p "$out/shard_$i"
        CUDA_VISIBLE_DEVICES=${gpus[$i]} OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
            python src/scripts/build_candidate_pool.py --model_name "$model" --root "$ROOT" --checkpoint_path "$ckpt" \
            --scan_dir "$scan" --site "$SITE" --use "$USE" --shard "$i" --n_shards "$n" \
            --out_dir "$out/shard_$i" "${cs[@]}" "${extra[@]}" > "$out/shard_$i/run.log" 2>&1 &
        pids+=($!)
    done
    failed=0
    for i in "${!pids[@]}"; do
        wait "${pids[$i]}" || { echo "$model shard $i FAILED (see $out/shard_$i/run.log)"; failed=1; }
    done
    if [ "$failed" -ne 0 ]; then status=1; continue; fi
    echo "=== $model merge $(date)"
    python src/scripts/build_candidate_pool.py --merge --out_dir "$out" 2>&1 | tee "$out/merge.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "$model merge FAILED"; status=1; }
done

echo "=== done $(date), status $status"
exit $status
