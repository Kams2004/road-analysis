#!/bin/sh
# Lowest CPU + idle IO priority so production containers / Java jobs on the host always win.
set -e
mkdir -p /work/.home /work/.ultralytics 2>/dev/null || true
case "$1" in
  test)   shift; cd /app && exec nice -n 19 python -m pytest -q tests -p no:cacheprovider "$@" ;;
  predict) shift; set -- python -m pothole.inference.predict "$@" ;;
  shell)  exec /bin/bash ;;
  python) ;;  # raw python command
  *)      set -- python -m pothole.pipeline "$@" ;;
esac
if ionice -c 3 true 2>/dev/null; then
  exec nice -n 19 ionice -c 3 "$@"
fi
exec nice -n 19 "$@"
