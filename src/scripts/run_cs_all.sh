#!/usr/bin/env bash
# Evaluate the user-study selectors on the critical shifts.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

export TAG=_cs
export MODELS=${MODELS:-"SAM SAM2.1 SAM3"}
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}
export GPUS=${GPUS//,/ }
TRANSFER_FROM=${TRANSFER_FROM-SAM3}
STEPS=${STEPS:-"pool us table"}
SMOKE=${SMOKE:-0}
export SMOKE
TASK_TYPE=${TASK_TYPE:-GPU}
read -r -a gpus <<< "$GPUS"
sfx=""; [ "$SMOKE" = "1" ] && sfx="_smoke"
export CS_DIR=${CS_DIR:-datasets/critical_shifts${sfx}}
US_TAG=${US_TAG:-_mp${sfx}}
LOG=exp_res/paper_cs${sfx}.log
mkdir -p exp_res
exec > >(tee -a "$LOG") 2>&1
status=0
echo "##### run_cs_all: CS_DIR=$CS_DIR MODELS=$MODELS GPUS=${gpus[*]} US_TAG=$US_TAG TRANSFER_FROM=$TRANSFER_FROM SMOKE=$SMOKE $(date)"

if [[ " $STEPS " == *" pool "* ]]; then
    echo "##### 1/3 candidate pools on the attacks $(date)"
    bash src/scripts/run_candidate_pool.sh || status=1
fi

if [[ " $STEPS " == *" us "* ]]; then
    echo "##### 2/3 the user-study selectors on the attacks $(date)"
    extra=(--task_type "$TASK_TYPE" --devices 0)
    [ "$SMOKE" = "1" ] && extra+=(--n_boot 200)
    for model in $MODELS; do
        pool=exp_res/pool_${model}_cs${sfx}
        if [ ! -f "$pool/pool.csv.gz" ]; then echo "$model: no pool in $pool"; status=1; continue; fi
        srcs=("$model")
        if [ -n "$TRANSFER_FROM" ] && [ "$TRANSFER_FROM" != "$model" ]; then srcs+=("$TRANSFER_FROM"); fi
        for src in "${srcs[@]}"; do
            if [ "$src" = "$model" ]; then out=exp_res/cb_${model}${US_TAG}_on_cs${sfx}
            else out=exp_res/cb_${src}${US_TAG}_on_${model}_cs${sfx}; fi
            if [ ! -f "exp_res/cb_${src}${US_TAG}/model_full.cbm" ]; then
                echo "no user-study selector exp_res/cb_${src}${US_TAG}"; status=1; continue
            fi
            mkdir -p "$out"
            echo "=== user-study selector of $src -> attacks of $model -> $out $(date)"
            CUDA_VISIBLE_DEVICES=${gpus[0]} python src/scripts/train_pool_catboost.py \
                --apply_model "exp_res/cb_${src}${US_TAG}" --pool_dir "$pool" --out_dir "$out" \
                --alpha_star_from "exp_res/cb_${model}${US_TAG}" "${extra[@]}" 2>&1 | tee "$out/run.log"
            [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "$src -> $model FAILED"; status=1; }
        done
    done
fi

if [[ " $STEPS " == *" table "* ]]; then
    echo "##### 3/3 the analysis table $(date)"
    python src/scripts/build_paper_table.py --tag "_cs${sfx}" --models $MODELS --transfer_from "$TRANSFER_FROM" \
        --alpha_star_from "cb_{model}${US_TAG}" \
        --selectors "cb_us=cb_{model}${US_TAG}_on_cs${sfx}" \
                    "cbT_us=cb_${TRANSFER_FROM}${US_TAG}_on_{model}_cs${sfx}" \
        --out "exp_res/paper_table_cs${sfx}" || status=1
fi

echo "##### done $(date), status $status (log: $LOG)"
exit $status
