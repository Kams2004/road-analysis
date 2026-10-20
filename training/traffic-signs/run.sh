#!/usr/bin/env bash
# VIASafe traffic-sign training - only ever touches its own compose project / container:
#   project  viasafe-signs-train   container viasafe-signs-train   network viasafe-signs-train-net
#
#   ./run.sh build                 build the image (viasafe-signs-train:latest)
#   ./run.sh notify-test           send a test e-mail (do this first)
#   ./run.sh all                   run / resume the whole pipeline in the background (detached)
#   ./run.sh <stage>               one stage in the background (download, verify_convert, train_detector,
#                                  build_crops, train_classifier, evaluate_calibrate, package)
#   ./run.sh status | logs | stop | reset <stage> [--purge] | preflight | smoke | test | shell
#   ./run.sh predict /work/<path> --det /work/models/signs_det_v1.pt --cls /work/models/signs_cls_v1.pt
# Options after the command: --set key=value, --no-mail, --force, --skip-preflight, --force-concurrent
# Env: WORK_DIR (./work), CPUS (6), MEM (12g), SHM (2g), FG=1 (foreground), BUILD_NET=host (build only)
set -euo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"

PROJECT="${COMPOSE_PROJECT:-viasafe-signs-train}"
NAME="viasafe-signs-train"
IMAGE="viasafe-signs-train:latest"
case "$PROJECT" in
  viasafe-signs-*) ;;
  *) echo "refusing: compose project name must be set and start with 'viasafe-signs-' (got '$PROJECT')"; exit 2 ;;
esac

if docker compose version >/dev/null 2>&1; then COMPOSE=(docker compose)
elif command -v docker-compose >/dev/null 2>&1; then COMPOSE=(docker-compose)
else echo "docker compose (v2) or docker-compose (v1) is required"; exit 2; fi
dc() { "${COMPOSE[@]}" -p "$PROJECT" -f "$HERE/docker-compose.yml" "$@"; }

export WORK_DIR="${WORK_DIR:-$HERE/work}"
mkdir -p "$WORK_DIR"
export WORK_DIR="$(cd "$WORK_DIR" && pwd)" HOST_WORK_DIR="$(cd "$WORK_DIR" && pwd)"
export CPUS="${CPUS:-6}" MEM="${MEM:-12g}" SHM="${SHM:-2g}"
export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
if [ -z "${HOST_SSH:-}" ] && [ -f "$HERE/.env" ]; then
  HOST_SSH="$(grep -E '^HOST_SSH=' "$HERE/.env" | tail -1 | cut -d= -f2- || true)"
fi
export HOST_SSH="${HOST_SSH:-ulrich@185.182.184.188}"

need_env() {
  [ -f "$HERE/.env" ] || { echo "missing $HERE/.env - create it from .env.example (SMTP_USER, SMTP_PASSWORD, NOTIFY_TO)"; exit 2; }
}
build() {
  if [ -n "${BUILD_NET:-}" ]; then docker build --network "$BUILD_NET" -t "$IMAGE" "$HERE"; else dc build; fi
}
ensure_image() { docker image inspect "$IMAGE" >/dev/null 2>&1 || build; }
running() { [ -n "$(docker ps -q --filter "name=^/${NAME}$")" ]; }
exists()  { [ -n "$(docker ps -aq --filter "name=^/${NAME}$")" ]; }

# Read-only host check of the other trainings (default: viasafe-pothole-train, from config.yaml
# preflight.blocking_containers). The result is passed to the container, whose preflight aborts + e-mails.
check_blockers() {
  local names running="" b
  names="$(grep -E '^[[:space:]]*blocking_containers:' "$HERE/config.yaml" | sed 's/.*\[//; s/\].*//; s/[",]/ /g')"
  for b in ${names:-viasafe-pothole-train}; do
    if [ -n "$(docker ps -q --filter "name=^/${b}$")" ]; then running="${running:+$running,}$b"; fi
  done
  export SIGNS_BLOCKERS_CHECKED=1 SIGNS_BLOCKERS_RUNNING="$running"
  if [ -n "$running" ]; then
    echo "WARNING: $running is still running - the preflight will abort (and e-mail) unless --force-concurrent"
  fi
}

host_info() {
  echo "host: $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg) | RAM available $(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo) GB" \
       "| swap $(awk '/SwapTotal/{printf "%.1f", $2/1048576}' /proc/meminfo) GB | free disk on $WORK_DIR: $(df -BG --output=avail "$WORK_DIR" | tail -1 | tr -d ' ')"
  echo "caps: ${CPUS} CPUs, ${MEM} RAM, no swap, oom_score_adj 1000, nice 19 / idle IO"
}

run_detached() {
  need_env; ensure_image
  if running; then echo "$NAME is already running - ./run.sh logs to follow, ./run.sh stop to stop it"; exit 1; fi
  exists && docker rm "$NAME" >/dev/null   # our own exited container only (exact name)
  host_info; check_blockers
  if [ "${FG:-0}" = "1" ]; then
    dc run --rm --name "$NAME" signs "$@"
  else
    dc run -d --name "$NAME" signs "$@" >/dev/null
    echo "started $NAME ($*) - the container first runs a preflight (aborts + e-mail if RAM/disk is short or"
    echo "viasafe-pothole-train is still running)"
    echo "follow: ./run.sh logs     state: ./run.sh status     stop (resumable): ./run.sh stop"
  fi
}

run_fg() { need_env; ensure_image; dc run --rm -T signs "$@"; }

cmd="${1:-help}"; shift || true
case "$cmd" in
  build)       build ;;
  all|download|verify_convert|verify-convert|train_detector|train-detector|build_crops|build-crops|train_classifier|train-classifier|evaluate_calibrate|evaluate-calibrate|package)
               run_detached "$cmd" "$@" ;;
  status|reset|notify-test) run_fg "$cmd" "$@" ;;
  preflight)   host_info; check_blockers; run_fg preflight "$@" ;;
  smoke)       export MEM="${MEM_SMOKE:-3g}" CPUS="${CPUS_SMOKE:-4}" SHM=512m; run_fg smoke "$@" ;;
  test)        export MEM=3g CPUS=2 SHM=256m; run_fg test "$@" ;;
  predict)     run_fg predict "$@" ;;
  shell)       need_env; ensure_image; dc run --rm signs shell ;;
  logs)        if exists; then docker logs -f --tail 200 "$NAME"; else tail -n 200 -F "$WORK_DIR/logs/pipeline.log"; fi ;;
  stop)        if running; then docker stop -t 60 "$NAME"; else echo "$NAME is not running"; fi ;;
  *)           sed -n '2,14p' "$0" ;;
esac
