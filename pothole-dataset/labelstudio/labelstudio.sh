#!/usr/bin/env bash
# Label Studio for the pothole kit, in Docker, capped at 2 CPUs / 2 GB, data persisted under the kit's work dir.
#   ./labelstudio/labelstudio.sh up       start (http://localhost:8085), serves work/frames + work/platform as local files
#   ./labelstudio/labelstudio.sh down     stop + remove the container (data stays in work/labelstudio)
#   ./labelstudio/labelstudio.sh status | logs
# Env: POTHOLEDS_WORK (default: <kit>/work), LS_PORT (8085), LS_IMAGE, LS_USER / LS_PASSWORD (optional
#      bootstrap admin account created on first start), LS_TOKEN (optional legacy API token for that account)
set -euo pipefail
KIT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${POTHOLEDS_WORK:-$KIT/work}"
NAME="potholeds-labelstudio"
IMAGE="${LS_IMAGE:-heartexlabs/label-studio:1.23.2}"
PORT="${LS_PORT:-8085}"
DATA="$WORK/labelstudio/data"
FRAMES="$WORK/frames"
PLATFORM="$WORK/platform"

case "${1:-}" in
  up)
    mkdir -p "$DATA" "$FRAMES" "$PLATFORM"
    if [ -n "$(docker ps -q --filter "name=^/${NAME}$")" ]; then echo "$NAME already running: http://localhost:$PORT"; exit 0; fi
    if [ -n "$(docker ps -aq --filter "name=^/${NAME}$")" ]; then docker rm "$NAME" >/dev/null; fi   # our own exited container
    extra=()
    if [ -n "${LS_USER:-}" ]; then
      extra+=(-e "LABEL_STUDIO_USERNAME=$LS_USER" -e "LABEL_STUDIO_PASSWORD=${LS_PASSWORD:?LS_PASSWORD needed with LS_USER}")
      [ -n "${LS_TOKEN:-}" ] && extra+=(-e "LABEL_STUDIO_USER_TOKEN=$LS_TOKEN" -e "LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN=true")
    fi
    docker run -d --name "$NAME" --cpus 2 -m 2g --memory-swap 2g --restart no \
      --user "$(id -u):$(id -g)" \
      -p "127.0.0.1:$PORT:8080" \
      -e LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
      -e LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/label-studio/files \
      -e LABEL_STUDIO_BASE_DATA_DIR=/label-studio/data \
      -e HOME=/label-studio/data \
      -e LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK=false \
      "${extra[@]}" \
      -v "$DATA:/label-studio/data" \
      -v "$FRAMES:/label-studio/files/frames:ro" \
      -v "$PLATFORM:/label-studio/files/platform:ro" \
      "$IMAGE" >/dev/null
    echo "starting $NAME ($IMAGE) ..."
    for _ in $(seq 1 90); do
      if curl -fsS -o /dev/null "http://localhost:$PORT/health" 2>/dev/null; then
        echo "Label Studio is up: http://localhost:$PORT"
        echo "local storage paths: /label-studio/files/frames (kit frames), /label-studio/files/platform (platform-pull)"
        exit 0
      fi
      sleep 2
    done
    echo "not answering yet - see: $0 logs"; exit 1 ;;
  down)
    if [ -n "$(docker ps -aq --filter "name=^/${NAME}$")" ]; then docker stop -t 20 "$NAME" >/dev/null || true; docker rm "$NAME" >/dev/null || true; echo "stopped $NAME (data kept in $DATA)"; else echo "$NAME is not running"; fi ;;
  status)
    docker ps -a --filter "name=^/${NAME}$" --format '{{.Names}}  {{.Status}}  {{.Ports}}' ;;
  logs)
    docker logs --tail 100 -f "$NAME" ;;
  *)
    sed -n '2,8p' "$0"; exit 2 ;;
esac
