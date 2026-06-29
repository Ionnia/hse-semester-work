#!/usr/bin/env bash
# Скачать с HPC-кластера HSE логи / ошибки / результаты charisma-экспериментов на локальную машину.
#
# Откуда:
#   логи/ошибки : ~/scripts/<job-name>-<jobid>.log  и  .err   (SLURM пишет их в каталог сабмита)
#   результаты  : ~/results/results-<jobid>/  (графики, results.json, metrics.csv/.md)
# Какие именно: только job-name'ы из локальных charisma/*.sbatch (6 экспериментов).
# job-id результатов вычисляются из имён логов → чужие results-* НЕ качаются.
#
# Запуск:  ./fetch_charisma_results.sh [DEST_DIR]
#   DEST_DIR по умолчанию: <папка скрипта>/charisma_runs/{logs,results}
set -euo pipefail

# --- параметры подключения (как в deploy_charisma_to_cluster.sh) ---
SSH_PORT=2222
SSH_KEY=~/.ssh/hse_cluster
SSH_USER=vkbaymakanov
SSH_HOST=cluster.hpc.hse.ru
REMOTE_SCRIPTS='~/scripts'     # где лежат .log/.err (туда `cd` делает queue-скрипт перед sbatch)
REMOTE_RESULTS='~/results'     # где лежат results-<jobid>/ (OUTPUT_DIR из .sbatch)

SSH_OPTS=(-p "$SSH_PORT" -i "$SSH_KEY" -o ConnectTimeout=20)
SSH_E="ssh -p ${SSH_PORT} -i ${SSH_KEY} -o ConnectTimeout=20"   # для rsync -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
shopt -s nullglob

DEST="${1:-$HERE/charisma_runs}"
LOGS_DIR="$DEST/logs"
RES_DIR="$DEST/results"
mkdir -p "$LOGS_DIR" "$RES_DIR"

# --- транспорт: rsync (инкрементально) либо scp как запас ---
HAVE_RSYNC=0; command -v rsync >/dev/null 2>&1 && HAVE_RSYNC=1
fetch() {  # $1 = удалённый путь/glob, $2 = локальный каталог-назначение
  if [[ $HAVE_RSYNC -eq 1 ]]; then
    rsync -az -e "$SSH_E" "${SSH_USER}@${SSH_HOST}:$1" "$2/" 2>/dev/null || true
  else
    # shellcheck disable=SC2086
    scp -r -P "$SSH_PORT" -i "$SSH_KEY" -o ConnectTimeout=20 "${SSH_USER}@${SSH_HOST}:$1" "$2/" 2>/dev/null || true
  fi
}

# --- job-name'ы из локальных charisma/*.sbatch ---
JOBNAMES=()
for d in "$HERE/lstm_classification/charisma" "$HERE/transformer_classification/charisma"; do
  for f in "$d"/*.sbatch; do
    jn="$(grep -m1 -oE 'job-name=[A-Za-z0-9_.-]+' "$f" | cut -d= -f2)"
    [[ -n "$jn" ]] && JOBNAMES+=("$jn")
  done
done

if [[ ${#JOBNAMES[@]} -eq 0 ]]; then
  echo "!! Не нашёл job-name в charisma/*.sbatch — нечего качать." >&2
  exit 1
fi

echo ">> Сервер: ${SSH_USER}@${SSH_HOST}"
echo ">> Эксперименты (${#JOBNAMES[@]}): ${JOBNAMES[*]}"
echo ">> Назначение: $DEST"

# --- список .log/.err этих экспериментов на кластере (для вычисления job-id) ---
PATTERNS=""
for jn in "${JOBNAMES[@]}"; do PATTERNS+=" ${jn}-*.log ${jn}-*.err"; done

REMOTE_LIST=""
REMOTE_LIST="$(ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SSH_HOST}" \
  "cd ${REMOTE_SCRIPTS} 2>/dev/null && ls -1 ${PATTERNS} 2>/dev/null" || true)"

if [[ -z "$REMOTE_LIST" ]]; then
  echo "!! На кластере нет логов charisma в ${REMOTE_SCRIPTS}."
  echo "   Возможно, задачи ещё не стартовали, или сабмит был не из ${REMOTE_SCRIPTS}."
  exit 0
fi

echo
echo ">> Найдено файлов логов/ошибок: $(echo "$REMOTE_LIST" | grep -c . )"

# --- 1) качаем .log/.err ---
for jn in "${JOBNAMES[@]}"; do
  fetch "${REMOTE_SCRIPTS}/${jn}-*.log" "$LOGS_DIR"
  fetch "${REMOTE_SCRIPTS}/${jn}-*.err" "$LOGS_DIR"
done

# --- 2) job-id из имён логов → качаем соответствующие results-<id>/ ---
IDS="$(echo "$REMOTE_LIST" | sed -nE 's/.*-([0-9]+)\.(log|err)$/\1/p' | sort -un)"
echo ">> job-id для выгрузки результатов: $(echo "$IDS" | tr '\n' ' ')"
for id in $IDS; do
  mkdir -p "$RES_DIR/results-$id"
  fetch "${REMOTE_RESULTS}/results-$id/" "$RES_DIR/results-$id"
done

# --- итог ---
echo
echo ">> Готово."
echo "   логи:       $LOGS_DIR  ($(find "$LOGS_DIR" -maxdepth 1 -type f \( -name '*.log' -o -name '*.err' \) | wc -l | tr -d ' ') файл(ов))"
echo "   результаты: $RES_DIR   ($(find "$RES_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ') каталог(ов) results-*)"
