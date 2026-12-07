# «Повышение качества и устойчивости моделей интерактивной сегментации при неточных ограничивающих рамках»

`src/scripts/` содержит экспериментальные скрипты для SAM ViT-B, SAM 2.1 Hiera-B+ и SAM 3 PE-L+. В `src/heatmaps/` находятся сетка для поиска критических сдвигов и адаптеры моделей. `src/reporting/` выгружает таблицы 1–5 и строит рисунки. [Формат данных](datasets/README.md)

## Установка

Для всех прогонов используйте Linux, Bash, Git, Python 3.12 с модулем `venv` и GPU NVIDIA с драйвером, поддерживающим CUDA 12.8. Из корня репозитория создайте одно окружение `.venv` для SAM, SAM 2.1 и SAM 3. [Сборки PyTorch с CUDA](https://pytorch.org/get-started/previous-versions/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=61,<82' wheel
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -r requirements-models.txt
python -m pip check
```

Сборка SAM 2 использует уже установленный PyTorch. `setuptools` сохраняет модуль `pkg_resources`, который импортирует SAM 3. Словарь токенизатора устанавливается с `open-clip-torch`. [Сборка SAM 2](https://raw.githubusercontent.com/facebookresearch/sam2/c2ec8e14a185632b0a5d8b161928ceb50197eddc/pyproject.toml) · [Документация setuptools](https://setuptools.pypa.io/en/latest/deprecated/pkg_resources.html)

Перед прогонами проверьте импорты, словарь и доступность GPU.

```bash
PYTHONPATH=src python - <<'PY'
import torch
from catboost import CatBoostRanker
from segment_anything import SamPredictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam3.model_builder import build_sam3_image_model
from heatmaps.sam3_adapter import find_bpe_path

assert torch.cuda.is_available(), 'PyTorch не видит GPU CUDA'
find_bpe_path()
print(torch.__version__, torch.cuda.get_device_name(0))
PY
```

Для выгрузки таблиц и рисунков по готовым экспериментальным CSV достаточно `python -m pip install -r requirements.txt`.

Распакуйте пользовательский архив в `datasets/BREPS_user_study/` и положите веса в следующие каталоги.

| Модель | Файл |
| --- | --- |
| SAM | `checkpoints/SAM/sam_vit_b_01ec64.pth` |
| SAM 2.1 | `checkpoints/SAM2.1/sam2.1_hiera_base_plus.pt` |
| SAM 3 | `checkpoints/SAM3/sam3.pt` |

При явно заданном `CKPT_SAM3=""` загрузчик берёт веса из `facebook/sam3` по лицензии модели. Для загрузки требуется доступ к весам. [SAM ViT-B](https://github.com/facebookresearch/segment-anything#model-checkpoints) · [SAM 2.1 Hiera-B+](https://github.com/facebookresearch/sam2#download-checkpoints) · [SAM 3](https://huggingface.co/facebook/sam3)

## Воспроизведение

Выполните команды из корня репозитория в активном окружении `.venv`.

```bash
# Для нескольких GPU задайте GPUS="0 1 2 3" и CUDA_VISIBLE_DEVICES=0,1,2,3.
export GPUS=0
export CUDA_VISIBLE_DEVICES=0
bash src/scripts/run_steer_models_scan.sh
bash src/scripts/run_paper_all.sh
bash src/scripts/run_sample_critical_shifts.sh
bash src/scripts/run_cs_all.sh
bash src/scripts/run_steer_universal.sh

for model in SAM SAM2.1 SAM3; do
    for mode in 0 1; do
        python src/scripts/plot_steer_layers.py --run_dir "exp_res/steer_scan_${model}" --mode "$mode"
    done
done
python src/reporting/export_paper_tables.py
python src/reporting/prepare_data.py
python src/reporting/make_schemes.py
python src/reporting/make_deciles_mm1.py
python src/reporting/make_figures.py
```

Пары критических сдвигов записываются в `datasets/critical_shifts/<model>/`. Экспериментальные результаты сохраняются в `exp_res/`, итоговые CSV и PNG — в `reports/`. Для построения таблиц на CPU нужны `exp_res/paper_table_{mp,cs}.csv`. Для рисунков дополнительно нужны `layers_mm{0,1}.csv` из `exp_res/steer_scan_<model>/`, а также `cos_own.csv` и `geometry.csv` из `exp_res/steer_universal/<model>_L2.norm3/`.

Для абляции из §5.1 передайте `--steering_only` скрипту `src/scripts/train_pool_catboost.py`. Скрипт обучит CatBoost на кандидатах стиринга и исходных масках при `α=0` с той же схемой фолдов. Например, используйте `--pool_dir exp_res/pool_SAM_mp --out_dir exp_res/cb_SAM_steering_only_mp`.

## Задержка на рамку

После `run_paper_all.sh` обучите ранжировщики для варианта без градиентных кандидатов на тех же пулах и фолдах. Затем измерьте задержку на одном GPU последовательно для всех моделей.

```bash
(
    set -e
    export CUDA_VISIBLE_DEVICES=0
    for model in SAM SAM2.1 SAM3; do
        python src/scripts/train_pool_catboost.py --pool_dir "exp_res/pool_${model}_mp" \
            --out_dir "exp_res/cb_${model}_without_grad_mp" --without_grad
        python src/scripts/benchmark_latency.py --model "$model"
    done
    python src/reporting/export_paper_tables.py --latency_dir exp_res/latency
)
```

Если для полного ранжировщика меняли число фолдов или seed, передайте те же `--folds` и `--seed` при обучении абляции. Для замеров можно передать готовый список рамок через `--manifest`. По умолчанию скрипт с seed 42 выбирает по 5 изображений из каждого набора и по 3 мобильные и 3 настольные рамки на изображение. Для пробного прогона можно уменьшить `--images_per_subset`, `--boxes_per_kind` и `--repeats`. Для результатов пробного прогона `run_paper_all.sh` используйте `--tag _mp_smoke`, абляцию с `--folds 2 --iterations 50` и отдельный `--out_dir exp_res/latency_smoke` у бенчмарка.

После прогрева каждый метод обрабатывает те же 300 рамок в каждом из 3 проходов при 4 потоках CPU. На одну рамку приходится полное время кодирования её изображения и время обработки рамки до получения маски на CPU. Кандидаты BoN и стиринга для одной рамки декодируются совместно. Замер включает вычисление признаков, подготовку данных и вызов CatBoost на CPU. В `exp_res/latency/<model>/` сохраняются список рамок, сырые замеры, медиана и p95, а также параметры окружения. Итоговые значения для трёх моделей записываются в `reports/tables/table_5.csv`.
