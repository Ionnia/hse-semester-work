#!/usr/bin/env bash
# Загрузить ВСЕ charisma-эксперименты (LSTM + Transformer) на HPC-кластер HSE (в ~/scripts).
#
# Грузит .py + .sbatch + .ipynb из:
#   lstm_classification/charisma/   и   transformer_classification/charisma/
# Файлы кладутся плоско в ~/scripts — туда же `cd` делают .sbatch перед запуском python.
#
# Запуск:  ./deploy_charisma_to_cluster.sh
# (из любого каталога — пути считаются относительно расположения самого скрипта)
#
# Дальше поставить задачи в очередь: ./queue_charisma_jobs.sh
set -euo pipefail

# --- параметры подключения (как в transformer_classification/deploy_to_cluster.sh) ---
SSH_PORT=2222
SSH_KEY=~/.ssh/hse_cluster
SSH_USER=vkbaymakanov
SSH_HOST=cluster.hpc.hse.ru
REMOTE_DIR='~/scripts'                # сюда `cd` делают .sbatch (см. строку `cd ~/scripts` в sbatch)

SSH_OPTS=(-p "$SSH_PORT" -i "$SSH_KEY" -o ConnectTimeout=20)
SCP_OPTS=(-P "$SSH_PORT" -i "$SSH_KEY" -o ConnectTimeout=20)   # scp использует -P (заглавная)

# --- что копируем (рядом с этим скриптом) ---
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
shopt -s nullglob   # пустой glob → пустой список, а не литерал

CHARISMA_DIRS=(
  "$HERE/lstm_classification/charisma"
  "$HERE/transformer_classification/charisma"
)

FILES=()
for d in "${CHARISMA_DIRS[@]}"; do
  for f in "$d"/*.py "$d"/*.sbatch "$d"/*.ipynb; do
    FILES+=("$f")
  done
done

if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "!! Не найдено ни одного файла в charisma-папках — нечего грузить." >&2
  echo "   Проверял: ${CHARISMA_DIRS[*]}" >&2
  exit 1
fi

echo ">> Целевой каталог: ${SSH_USER}@${SSH_HOST}:${REMOTE_DIR}"
echo ">> Файлов к загрузке: ${#FILES[@]}"
printf '   - %s\n' "${FILES[@]#"$HERE"/}"

ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" "mkdir -p ${REMOTE_DIR}"
scp "${SCP_OPTS[@]}" "${FILES[@]}" "${SSH_USER}@${SSH_HOST}:${REMOTE_DIR}/"

echo ">> Готово. Загруженные .py / .sbatch на кластере:"
ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" \
  "ls -la ${REMOTE_DIR}/*_starembed_random_subset.* ${REMOTE_DIR}/*_starembed_random_window.* ${REMOTE_DIR}/*_starembed_day_bins.* 2>/dev/null"
