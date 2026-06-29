#!/bin/bash
#SBATCH --job-name=lstm_no_aug
#SBATCH --error=lstm_no_aug-%j.err
#SBATCH --output=lstm_no_aug-%j.log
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
# БАЗЛАЙН БЕЗ аугментаций: в .py train_ds создаётся с augment=False (как и val) —
# и train, и val/test берут первые MAX_LENGTH точек. STRATEGY/EXPANSION_FACTOR не влияют.
# DATA_DIR         — каталог с StarEmbed_final_{train,val,test}.parquet
# OUTPUT_DIR       — куда писать графики, results.json, metrics.csv
# NUM_EPOCHS       — верхняя граница эпох (ранняя остановка обычно срабатывает раньше)
# LR               — базовый learning rate (масштабируй ВМЕСТЕ с BATCH_SIZE: ~2e-3 @ 3072 vs 1e-3 @ 1024)
# BATCH_SIZE       — размер батча (пусто → авто=1024); при изменении не забудь масштабировать LR
# N_JOBS           — воркеры препроцессинга (= cpus-per-task)
export DATA_DIR=~/datasets/StarEmbed
export OUTPUT_DIR=~/results/results-${SLURM_JOB_ID}
export NUM_EPOCHS=200
export PATIENCE=20
export LR=1e-3
export BATCH_SIZE=1024
export EXPANSION_FACTOR=1
export N_JOBS=${SLURM_CPUS_PER_TASK:-4}

# --- НАЗНАЧЕНИЕ: честная точка отсчёта для прогонов аугментаций ---
# Режим обучения совпадает с *_random_subset/_window/_day_bins: PATIENCE=20, warmup+cosine LR
# (NUM_EPOCHS=200 = горизонт cosine; при ранней остановке спад частичный, главный эффект — warmup),
# фикс mjd_delta (здесь no-op: augment=False → первые T точек, mjd_delta уже стартует с 0).
# Имена моделей в результатах те же ("2. Deep BiLSTM", "6. Conv1d+LSTM") → сравнение строка-в-строку.

# ipython, как в инструкции HPC HSE; можно заменить на python — поведение идентично.
python lstm_classification_starembed_no_aug.py
