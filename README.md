# Код статьи «Повышение качества и устойчивости моделей интерактивной сегментации при неточных ограничивающих рамках»

`src/scripts/` содержит экспериментальные скрипты для SAM ViT-B, SAM 2.1 Hiera-B+ и SAM 3 PE-L+. В `src/heatmaps/` находятся сетка для поиска критических сдвигов и адаптеры моделей. `src/reporting/` выгружает таблицы 1–4 и строит рисунки. Каталог можно перенести целиком и запустить отдельно от BREPS. [Формат данных](datasets/README.md)

## Окружение

Для полного прогона используйте Linux, Bash, Python 3.12 и CUDA. Команды выполняются из `paper_state`. PyTorch и основные зависимости устанавливаются в активное окружение. [PyTorch 2.10](https://pytorch.org/get-started/previous-versions/) · [SAM 2](https://github.com/facebookresearch/sam2/blob/main/INSTALL.md) · [SAM 3 0.1.4](https://pypi.org/project/sam3/0.1.4/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
SAM2_BUILD_CUDA=0 python -m pip install -r requirements-models.txt
python -m pip install --no-deps open-clip-torch==2.32.0
```

Для выгрузки таблиц и рисунков по готовым экспериментальным CSV достаточно `python -m pip install -r requirements.txt`. Для отдельного окружения SAM 3 можно задать `BREPS_SAM3_ENV` с именем conda-окружения.

Распакуйте пользовательский архив в `datasets/BREPS_user_study/` и положите веса в следующие каталоги.

| Модель | Файл |
| --- | --- |
| SAM | `checkpoints/SAM/sam_vit_b_01ec64.pth` |
| SAM 2.1 | `checkpoints/SAM2.1/sam2.1_hiera_base_plus.pt` |
| SAM 3 | `checkpoints/SAM3/sam3.pt` |

При явно заданном `CKPT_SAM3=""` загрузчик берёт веса из `facebook/sam3` по лицензии модели. Для загрузки требуется доступ к весам. [SAM ViT-B](https://github.com/facebookresearch/segment-anything#model-checkpoints) · [SAM 2.1 Hiera-B+](https://github.com/facebookresearch/sam2#download-checkpoints) · [SAM 3](https://huggingface.co/facebook/sam3)

## Воспроизведение

```bash
# Для нескольких GPU укажите, например, GPUS="0 1 2 3".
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
