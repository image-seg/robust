#!/usr/bin/env bash
# Compute cosine similarities between steering directions across datasets.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

ROOT=${ROOT:-datasets/BREPS_user_study}
CKPTS=${CKPTS:-checkpoints}
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
CKPT_SAM=${CKPT_SAM:-$CKPTS/SAM/sam_vit_b_01ec64.pth}
CKPT_SAM21=${CKPT_SAM21:-$CKPTS/SAM2.1/sam2.1_hiera_base_plus.pt}
CKPT_SAM3=${CKPT_SAM3-$CKPTS/SAM3/sam3.pt}
MODELS=${MODELS:-"SAM SAM2.1 SAM3"}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}
GPUS=${GPUS//,/ }                 # "0,1,2" or "0 1 2"
THREADS=${THREADS:-8}
SMOKE=${SMOKE:-0}

extra=()
suffix=""
if [ "$SMOKE" = "1" ]; then
    extra=(--limit_images 2)
    suffix="${suffix}_smoke"
fi
read -r -a gpus <<< "$GPUS"
read -r -a models <<< "$MODELS"
n=${#gpus[@]}
mkdir -p exp_res/steer_universal
LOG=exp_res/steer_universal/run_L2.norm3${suffix}.log
exec > >(tee -a "$LOG") 2>&1
echo "##### run_steer_universal: MODELS=$MODELS GPUS=${gpus[*]} SMOKE=$SMOKE $(date)"

run_model() {
    local model=$1 gpu=$2 ckpt
    case "$model" in
        SAM)    ckpt=$CKPT_SAM ;;
        SAM2.1) ckpt=$CKPT_SAM21 ;;
        SAM3)   ckpt=$CKPT_SAM3 ;;
        *)      echo "unknown model $model"; return 1 ;;
    esac
    local scan=exp_res/steer_scan_${model}
    [ "$SMOKE" = "1" ] && scan="${scan}_smoke"
    local out=exp_res/steer_universal/${model}_L2.norm3${suffix}
    mkdir -p "$out"
    [ -f "$scan/vectors.npz" ] || { echo "$model: no scan in $scan"; return 1; }
    echo "=== $model steering similarity on GPU $gpu -> $out"
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
        python src/scripts/steer_universal.py --model_name "$model" --root "$ROOT" --checkpoint_path "$ckpt" \
        --scan_dir "$scan" --out_dir "$out" "${extra[@]}"
}

pids=()
for g in "${!gpus[@]}"; do
    (
        st=0
        for j in "${!models[@]}"; do
            [ $((j % n)) -eq "$g" ] || continue
            run_model "${models[$j]}" "${gpus[$g]}" || st=1
        done
        exit $st
    ) &
    pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "##### done $(date), status $status (log: $LOG)"
exit $status
