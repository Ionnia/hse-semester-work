#!/bin/bash
#SBATCH --job-name=transformer_starembed
#SBATCH --error=transformer_starembed-%j.err
#SBATCH --output=transformer_starembed-%j.log
#SBATCH --time=32:00:00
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
export DATA_DIR=~/datasets/StarEmbed
export OUTPUT_DIR=~/results/results-${SLURM_JOB_ID}
export NUM_EPOCHS=200
export PATIENCE=20
export N_JOBS=${SLURM_CPUS_PER_TASK:-4}

# ipython, как в инструкции HPC HSE; можно заменить на python — поведение идентично.
python transformer_classification_starembed_multi_basic.py
