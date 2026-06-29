#!/usr/bin/env bash
# Поставить в очередь SLURM ВСЕ charisma-эксперименты (6 задач: 3 LSTM + 3 Transformer).
#
# Предполагается, что .py и .sbatch уже загружены в ~/scripts
# (сначала запусти ./deploy_charisma_to_cluster.sh).
#
# Список .sbatch берётся из локальных charisma-папок — синхронен с тем, что задеплоено.
#
# Запуск:  ./queue_charisma_jobs.sh        # с подтверждением
#          ./queue_charisma_jobs.sh -y     # без подтверждения
set -euo pipefail

# --- параметры подключения ---
SSH_PORT=2222
SSH_KEY=~/.ssh/hse_cluster
SSH_USER=vkbaymakanov
SSH_HOST=cluster.hpc.hse.ru
REMOTE_DIR='~/scripts'                # туда загружены .py/.sbatch и оттуда submit'имся

SSH_OPTS=(-p "$SSH_PORT" -i "$SSH_KEY" -o ConnectTimeout=20)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
shopt -s nullglob

ASSUME_YES=0
[[ "${1:-}" == "-y" || "${1:-}" == "--yes" ]] && ASSUME_YES=1

# --- имена .sbatch из локальных charisma-папок ---
SBATCH_NAMES=()
for d in "$HERE/lstm_classification/charisma" "$HERE/transformer_classification/charisma"; do
  for f in "$d"/*.sbatch; do
    SBATCH_NAMES+=("$(basename "$f")")
  done
done

if [[ ${#SBATCH_NAMES[@]} -eq 0 ]]; then
  echo "!! Не найдено .sbatch в charisma-папках — нечего ставить в очередь." >&2
  exit 1
fi

echo ">> Сервер: ${SSH_USER}@${SSH_HOST}  (каталог ${REMOTE_DIR})"
echo ">> В очередь уйдут ${#SBATCH_NAMES[@]} задач(и):"
printf '   - %s\n' "${SBATCH_NAMES[@]}"

if [[ $ASSUME_YES -ne 1 ]]; then
  read -r -p ">> Отправить в очередь? [y/N] " ans
  [[ "$ans" =~ ^[Yy]$ ]] || { echo "Отменено."; exit 0; }
fi

# --- собрать удалённую команду: cd → sbatch каждого → показать очередь ---
REMOTE_CMD="cd ${REMOTE_DIR} || { echo 'нет каталога ${REMOTE_DIR} — сначала deploy'; exit 1; }"
for n in "${SBATCH_NAMES[@]}"; do
  REMOTE_CMD+="; echo '--- sbatch ${n}'; sbatch '${n}'"
done
REMOTE_CMD+="; echo; echo '=== Очередь (${SSH_USER}) ==='; squeue -u ${SSH_USER} -o '%.18i %.30j %.8T %.10M %.6D %R'"

ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" "${REMOTE_CMD}"

echo ">> Готово. Логи и результаты появятся в ~/scripts/<job>-<id>.{log,err} и ~/results/results-<id>/."
