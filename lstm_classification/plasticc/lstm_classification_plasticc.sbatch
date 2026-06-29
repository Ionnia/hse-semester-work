#!/bin/bash
#SBATCH --job-name=lstm_plasticc
#SBATCH --error=lstm_plasticc-%j.err
#SBATCH --output=lstm_plasticc-%j.log
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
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
# DATA_DIR    — каталог с {train,validation,test}_plasticc.parquet
# OUTPUT_DIR  — куда писать графики, results.json, metrics.csv
# NUM_EPOCHS  — верхняя граница эпох (ранняя остановка обычно срабатывает раньше)
# PATIENCE    — эпох без улучшения val-loss до остановки
# LR          — базовый learning rate (масштабируй ВМЕСТЕ с BATCH_SIZE: ~2e-3 @ 3072 vs 1e-3 @ 1024)
# BATCH_SIZE  — размер батча (пусто → авто=1024); при изменении не забудь масштабировать LR
# N_JOBS      — воркеры препроцессинга (= cpus-per-task)
export DATA_DIR=~/datasets/Plasticc
export OUTPUT_DIR=~/results/results-${SLURM_JOB_ID}
export NUM_EPOCHS=200
export PATIENCE=10
export LR=2e-3
export BATCH_SIZE=3072
export N_JOBS=${SLURM_CPUS_PER_TASK:-4}

python lstm_classification_plasticc.py
