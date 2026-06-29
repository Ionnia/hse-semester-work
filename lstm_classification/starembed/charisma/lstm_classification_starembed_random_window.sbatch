#!/bin/bash
#SBATCH --job-name=lstm_random_window
#SBATCH --error=lstm_random_window-%j.err
#SBATCH --output=lstm_random_window-%j.log
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --constraint="type_a|type_b|type_c"
#SBATCH --mail-type=ALL
#SBATCH --mail-user=vkbaymakanov@edu.hse.ru

module purge
module load Python

# --- окружение conda ---
conda deactivate
conda activate kursach310

# --- перейти в каталог со скриптом ---
cd ~/scripts

# --- конфигурация прогона через переменные окружения (читаются скриптом) ---
# Стратегия аугментации (STRATEGY) ЗАФИКСИРОВАНА В .py (STRATEGY = "random_window"),
# а не задаётся через переменную окружения — этот .sbatch запускает именно её вариант.
# DATA_DIR         — каталог с StarEmbed_final_{train,val,test}.parquet
# OUTPUT_DIR       — куда писать графики, results.json, metrics.csv
# NUM_EPOCHS       — верхняя граница эпох (ранняя остановка обычно срабатывает раньше)
# LR               — базовый learning rate (масштабируй ВМЕСТЕ с BATCH_SIZE: ~2e-3 @ 3072 vs 1e-3 @ 1024)
# BATCH_SIZE       — размер батча (пусто → авто=1024); при изменении не забудь масштабировать LR
# EXPANSION_FACTOR — во сколько сэмплов разворачивается длинная кривая (здесь =1: сравниваем стратегии)
# N_JOBS           — воркеры препроцессинга (= cpus-per-task)
export DATA_DIR=~/datasets/StarEmbed
export OUTPUT_DIR=~/results/results-${SLURM_JOB_ID}
export NUM_EPOCHS=200
export PATIENCE=20
export LR=1e-3
export BATCH_SIZE=1024
export EXPANSION_FACTOR=1
export N_JOBS=${SLURM_CPUS_PER_TASK:-4}

# --- ФИКС train/eval skew (внесён в .py: LightCurveDataset.__getitem__) ---
# mjd_delta переанкоривается к первой оставшейся точке ПОСЛЕ подвыборки, поэтому train
# и детерминированная val/test-обрезка (первые T точек) видят одну шкалу времени.
# Гиперпараметры выше намеренно НЕ изменены — прогон изолирует эффект фикса (сравнение
# с no-aug базлайном остаётся честным). Активны: PATIENCE=20 и warmup+cosine LR (как у
# трансформера; NUM_EPOCHS=200 = горизонт cosine — при ранней остановке спад частичный,
# главный эффект даёт warmup). Опциональный рычаг при недообучении: export EXPANSION_FACTOR=2.

# ipython, как в инструкции HPC HSE; можно заменить на python — поведение идентично.
python lstm_classification_starembed_random_window.py
