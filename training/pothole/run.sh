#!/usr/bin/env bash
# VIASafe pothole training - only ever touches its own compose project / container:
#   project  viasafe-pothole-train   container viasafe-pothole-train   network viasafe-pothole-train-net
#
#   ./run.sh build                 build the image (viasafe-pothole-train:latest)
#   ./run.sh notify-test           send a test e-mail (do this first)
#   ./run.sh all                   run / resume the whole pipeline in the background (detached)
#   ./run.sh <stage>               one stage in the background (download, verify_convert, train_detector,
#                                  build_crops, train_classifier, train_severity, evaluate_calibrate, package)
#   ./run.sh v3 | v3-smoke         detector v3 (pothole + degraded_road) on /work/data/v3, e-mail follow-up
#   ./run.sh cls2 | cls2-smoke     crop classifier v2 (pothole / degraded_road / not_pothole) on /work/cls_v2/data,
#                                  e-mail follow-up; cls2-build = cut the crops, cls2-eval = score the production classifier
#   ./run.sh pv-trial | pv-trial-smoke   parked vehicles: trial of a picture classifier (real / moving / off-road) on the
#                                  reviewed detections in /work/pv, whole videos held out; nothing is installed
#   ./run.sh status | logs | stop | reset <stage> [--purge] | preflight | smoke | test | shell
#   ./run.sh predict /work/<path> --det /work/models/pothole_det_v1.pt --cls /work/models/pothole_cls_v1.pt
# Env: WORK_DIR (./work), CPUS (6), MEM (12g), SHM (2g), FG=1 (foreground), BUILD_NET=host (build only)
set -euo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"

PROJECT="${COMPOSE_PROJECT:-viasafe-pothole-train}"
NAME="viasafe-pothole-train"
IMAGE="viasafe-pothole-train:latest"
case "$PROJECT" in
  viasafe-pothole-*) ;;
  *) echo "refusing: compose project name must be set and start with 'viasafe-pothole-' (got '$PROJECT')"; exit 2 ;;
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
export HOST_SSH="${HOST_SSH:-$(id -un)@$(hostname -I 2>/dev/null | awk '{print $1}')}"

need_env() {
  [ -f "$HERE/.env" ] || { echo "missing $HERE/.env - create it from .env.example (SMTP_USER, SMTP_PASSWORD, NOTIFY_TO, KAGGLE_*)"; exit 2; }
}
build() {
  if [ -n "${BUILD_NET:-}" ]; then docker build --network "$BUILD_NET" -t "$IMAGE" "$HERE"; else dc build; fi
}
ensure_image() { docker image inspect "$IMAGE" >/dev/null 2>&1 || build; }
running() { [ -n "$(docker ps -q --filter "name=^/${NAME}$")" ]; }
exists()  { [ -n "$(docker ps -aq --filter "name=^/${NAME}$")" ]; }

host_info() {
  echo "host: $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg) | RAM available $(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo) GB" \
       "| swap $(awk '/SwapTotal/{printf "%.1f", $2/1048576}' /proc/meminfo) GB | free disk on $WORK_DIR: $(df -BG --output=avail "$WORK_DIR" | tail -1 | tr -d ' ')"
  echo "caps: ${CPUS} CPUs, ${MEM} RAM, no swap, oom_score_adj 1000, nice 19 / idle IO"
}

run_detached() {
  need_env; ensure_image
  if running; then echo "$NAME is already running - ./run.sh logs to follow, ./run.sh stop to stop it"; exit 1; fi
  exists && docker rm "$NAME" >/dev/null   # our own exited container only (exact name)
  host_info
  if [ "${FG:-0}" = "1" ]; then
    dc run --rm --name "$NAME" pothole "$@"
  else
    dc run -d --name "$NAME" pothole "$@" >/dev/null
    echo "started $NAME ($*) - the container first runs a preflight (aborts + e-mail if RAM/disk is short)"
    echo "follow: ./run.sh logs     state: ./run.sh status     stop (resumable): ./run.sh stop"
  fi
}

run_fg() { need_env; ensure_image; dc run --rm -T pothole "$@"; }

cmd="${1:-help}"; shift || true
case "$cmd" in
  build)       build ;;
  all|download|verify_convert|verify-convert|train_detector|train-detector|build_crops|build-crops|train_classifier|train-classifier|train_severity|train-severity|evaluate_calibrate|evaluate-calibrate|package)
               run_detached "$cmd" "$@" ;;
  v3)          run_detached python /project/scripts/train_v3_server.py "$@" ;;   # detector v3, e-mail follow-up
  v3-smoke)    run_detached python /project/scripts/train_v3_server.py --out /work/v3-smoke --epochs 1 \
                 --fraction 0.02 --imgsz 320 --no-compare --tag "v3 SMOKE TEST" "$@" ;;
  det4-build)  run_fg python /project/scripts/build_det_v4.py "$@" ;;              # dataset v3 + reviewed frames
  det4-eval)   run_fg python /project/scripts/eval_det_v4.py "$@" ;;               # detectors on held-out reviews
  det4)        run_detached python /project/scripts/train_v3_server.py --data /work/det_v4/data/data.yaml \
                 --base /work/v3/train/weights/best.pt --out /work/det_v4/run --epochs 25 --patience 8 --lr0 0.001 \
                 --tag v4 --title "Pothole detector v4" "$@" ;;                    # fine-tune of v3, e-mail follow-up
  det4-smoke)  run_detached python /project/scripts/train_v3_server.py --data /work/det_v4/data/data.yaml \
                 --base /work/v3/train/weights/best.pt --out /work/det_v4/run-smoke --epochs 1 --fraction 0.02 \
                 --imgsz 320 --no-compare --tag "v4 SMOKE TEST" --title "Pothole detector v4" "$@" ;;
  cls2)        run_detached python /project/scripts/train_cls_v2_server.py "$@" ;;   # crop classifier v2, e-mail follow-up
  cls2-smoke)  run_detached python /project/scripts/train_cls_v2_server.py --out /work/cls_v2/run-smoke --epochs 1 \
                 --fraction 0.05 --tag "classifier v2 SMOKE TEST" "$@" ;;   # with the final comparison: whole chain
  cls2-build)  run_fg python /project/scripts/build_cls_v2.py "$@" ;;               # crops from frames + decisions
  pv-trial)    run_detached python /project/scripts/train_pv_cls_trial.py "$@" ;;   # parked vehicles: picture classifier
                                                                                    # trial on /work/pv (held-out videos, e-mails)
  pv-trial-smoke) run_fg python /project/scripts/train_pv_cls_trial.py --out /work/pv/trial-smoke --limit 150 --folds 2 \
                 --epochs 1 --no-mail "$@" ;;
  cls2-score)  run_fg python /project/scripts/score_reviews.py "$@" ;;              # P(road damage) of reviewed detections
  cls2-eval)   run_fg python /project/scripts/train_cls_v2_server.py --eval-only "$@" ;;   # production classifier on the test boxes
  status|reset|notify-test) run_fg "$cmd" "$@" ;;
  preflight)   host_info; run_fg python -c "from pothole.pipeline import preflight; from pothole.common import load_config; preflight(load_config(), None); print('preflight OK')" ;;
  smoke)       export MEM="${MEM_SMOKE:-3g}" CPUS="${CPUS_SMOKE:-4}" SHM=512m; run_fg smoke "$@" ;;
  test)        export MEM=3g CPUS=2 SHM=256m; run_fg test "$@" ;;
  predict)     run_fg predict "$@" ;;
  shell)       need_env; ensure_image; dc run --rm pothole shell ;;
  logs)        if exists; then docker logs -f --tail 200 "$NAME"; else tail -n 200 -F "$WORK_DIR/logs/pipeline.log"; fi ;;
  stop)        if running; then docker stop -t 60 "$NAME"; else echo "$NAME is not running"; fi ;;
  *)           sed -n '2,15p' "$0" ;;
esac
