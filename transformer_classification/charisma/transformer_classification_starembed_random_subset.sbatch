#!/bin/bash
#SBATCH --job-name=transformer_random_subset
#SBATCH --error=transformer_random_subset-%j.err
#SBATCH --output=transformer_random_subset-%j.log
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --constraint="type_a|type_b|type_c"
#SBATCH --mail-type=ALL
#SBATCH --mail-user=vkbaymakanov@edu.hse.ru

module purge
module load Python

# --- окружение conda (замените 'test' на имя своего env с torch/sklearn/seaborn/joblib) ---
conda deactivate
conda activate kursach310

# --- перейти в каталог со скриптом (поправьте путь под свой логин) ---
cd ~/scripts

# --- конфигурация прогона через переменные окружения (читаются скриптом) ---
# DATA_DIR    — каталог с StarEmbed_final_{train,val,test}.parquet
# OUTPUT_DIR  — куда писать графики, results.json, metrics.csv
# NUM_EPOCHS  — верхняя граница эпох (ранняя остановка обычно срабатывает раньше)
# N_JOBS      — воркеры препроцессинга (= cpus-per-task)
# EXPANSION_FACTOR — во сколько сэмплов разворачивать длинную кривую (аугментация)
# STRATEGY стратегия аугментации длинных кривых ЗАФИКСИРОВАНА в .py (random_subset).
export DATA_DIR=~/datasets/StarEmbed
export OUTPUT_DIR=~/results/results-${SLURM_JOB_ID}
export NUM_EPOCHS=200
export PATIENCE=20
export N_JOBS=${SLURM_CPUS_PER_TASK:-4}
export EXPANSION_FACTOR=1

# --- ФИКС train/eval skew (внесён в .py: LightCurveDataset.__getitem__) ---
# mjd_delta переанкоривается к первой оставшейся точке ПОСЛЕ подвыборки, поэтому train
# и детерминированная val/test-обрезка (первые T точек) видят одну шкалу времени.
# Гиперпараметры выше намеренно НЕ изменены — прогон изолирует эффект фикса (сравнение
# с no-aug базлайном остаётся честным). Опциональный 2-й проход при недообучении
# (ранняя остановка, пока train_loss ещё падает): export PATIENCE=20 и/или EXPANSION_FACTOR=2.

# ipython, как в инструкции HPC HSE; можно заменить на python — поведение идентично.
python transformer_classification_starembed_random_subset.py
