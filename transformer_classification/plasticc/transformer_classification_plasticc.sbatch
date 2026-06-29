#!/bin/bash
#SBATCH --job-name=transformer_plasticc
#SBATCH --error=transformer_plasticc-%j.err
#SBATCH --output=transformer_plasticc-%j.log
#SBATCH --time=24:00:00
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
# LR          — learning rate (трансформер тюнился на 3e-4; масштабируй вместе с BATCH_SIZE)
# BATCH_SIZE  — размер батча (пусто → авто=1024; 768 — как у wide-head на длине 512)
# N_JOBS      — воркеры препроцессинга (= cpus-per-task)
export DATA_DIR=~/datasets/Plasticc
export OUTPUT_DIR=~/results/results-${SLURM_JOB_ID}
export NUM_EPOCHS=200
export PATIENCE=10
export LR=3e-4
export BATCH_SIZE=768
export N_JOBS=${SLURM_CPUS_PER_TASK:-4}

python transformer_classification_plasticc.py
