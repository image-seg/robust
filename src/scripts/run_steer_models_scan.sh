#!/usr/bin/env bash
# Scan decoder layers and estimate directions on COCO-MVal A.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

ROOT=${ROOT:-datasets/BREPS_user_study}
CKPTS=${CKPTS:-checkpoints}
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
CKPT_SAM=${CKPT_SAM:-$CKPTS/SAM/sam_vit_b_01ec64.pth}
CKPT_SAM21=${CKPT_SAM21:-$CKPTS/SAM2.1/sam2.1_hiera_base_plus.pt}
CKPT_SAM3=${CKPT_SAM3-$CKPTS/SAM3/sam3.pt}
MODELS=${MODELS:-"SAM SAM2.1 SAM3"}
SMOKE=${SMOKE:-0}
status=0

ALPHAS=${ALPHAS:-}
extra=()
suffix=${SUFFIX:-}
[ -n "$ALPHAS" ] && extra=(--alphas "$ALPHAS")
if [ "$SMOKE" = "1" ]; then
    extra=(--limit_images 2 --folds 2 --alphas 1,4)
    suffix="${suffix}_smoke"
fi

for model in $MODELS; do
    case "$model" in
        SAM)    ckpt=$CKPT_SAM ;;
        SAM2.1) ckpt=$CKPT_SAM21 ;;
        SAM3)   ckpt=$CKPT_SAM3 ;;
        *)      echo "unknown model $model"; status=1; continue ;;
    esac
    out=exp_res/steer_scan_${model}${suffix}
    mkdir -p "$out"
    echo "=== $model scan $(date)"
    python src/scripts/steer_models_scan.py --model_name "$model" --root "$ROOT" --checkpoint_path "$ckpt" \
        --out_dir "$out" "${extra[@]}" 2>&1 | tee "$out/run.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "$model scan FAILED"; status=1; }
done

echo "=== done $(date), status $status"
exit $status
