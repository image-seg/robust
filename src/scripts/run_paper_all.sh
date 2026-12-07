#!/usr/bin/env bash
# Build m+p candidate pools, train the selectors, and assemble the results.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

export USE=mp
export TAG=_mp
export MODELS=${MODELS:-"SAM SAM2.1 SAM3"}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}
export GPUS=${GPUS//,/ }
TRANSFER_FROM=${TRANSFER_FROM-SAM3}
STEPS=${STEPS:-"pool cb table"}
SMOKE=${SMOKE:-0}
export SMOKE
read -r -a gpus <<< "$GPUS"
suffix=""; [ "$SMOKE" = "1" ] && suffix="_smoke"
LOG=exp_res/paper_all${TAG}${suffix}.log
mkdir -p exp_res
exec > >(tee -a "$LOG") 2>&1
status=0
echo "##### run_paper_all: USE=$USE TAG=$TAG MODELS=$MODELS GPUS=${gpus[*]} TRANSFER_FROM=$TRANSFER_FROM SMOKE=$SMOKE $(date)"

if [[ " $STEPS " == *" pool "* ]]; then
    echo "##### 1/3 candidate pools $(date)"
    bash src/scripts/run_candidate_pool.sh || status=1
fi

if [[ " $STEPS " == *" cb "* ]]; then
    echo "##### 2/3 CatBoost and transfer $(date)"
    GPU=${gpus[0]} TRANSFER_FROM=$TRANSFER_FROM bash src/scripts/run_pool_catboost.sh || status=1
fi

if [[ " $STEPS " == *" table "* ]]; then
    echo "##### 3/3 the analysis table $(date)"
    python src/scripts/build_paper_table.py --tag "${TAG}${suffix}" --models $MODELS --transfer_from "$TRANSFER_FROM" \
        --out "exp_res/paper_table${TAG}${suffix}" \
        || status=1
fi

echo "##### done $(date), status $status (log: $LOG)"
exit $status
