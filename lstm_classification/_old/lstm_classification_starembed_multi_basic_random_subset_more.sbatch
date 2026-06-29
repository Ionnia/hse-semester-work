#!/bin/bash
#SBATCH --job-name=lstm_starembed
#SBATCH --error=lstm_starembed-%j.err
#SBATCH --output=lstm_starembed-%j.log
#SBATCH --time=06:00:00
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
# DATA_DIR         — каталог с StarEmbed_final_{train,val,test}.parquet
# OUTPUT_DIR       — куда писать графики, results.json, metrics.csv
# NUM_EPOCHS       — верхняя граница эпох (ранняя остановка обычно срабатывает раньше)
# LR               — базовый learning rate (масштабируй ВМЕСТЕ с BATCH_SIZE: ~2e-3 @ 3072 vs 1e-3 @ 1024)
# BATCH_SIZE       — размер батча (пусто → авто=1024); при изменении не забудь масштабировать LR
# EXPANSION_FACTOR — во сколько сэмплов разворачивается длинная кривая (аугментация)
# N_JOBS           — воркеры препроцессинга (= cpus-per-task)
export DATA_DIR=~/datasets/StarEmbed
export OUTPUT_DIR=~/results/results-${SLURM_JOB_ID}
export NUM_EPOCHS=500
export PATIENCE=10
export LR=2e-3
export BATCH_SIZE=3072
export EXPANSION_FACTOR=10
export N_JOBS=${SLURM_CPUS_PER_TASK:-4}

# ipython, как в инструкции HPC HSE; можно заменить на python — поведение идентично.
python lstm_classification_starembed_multi_basic_random_subset_more.py
