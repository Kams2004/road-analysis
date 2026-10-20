#!/usr/bin/env bash
# Wrapper: ./run.sh <command> [options]  ==  python3 -m potholeds <command> [options]
#   ./run.sh scan VIDEO...        ./run.sh extract      ./run.sh prelabel
#   ./run.sh labelstudio up|down  ./run.sh export work/ls_export.json      ./run.sh test
# Heavy steps run in Docker (road-analysis-api_api:latest, --cpus 4 -m 4g, one job at a time).
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-help}" in
  test) shift; PY="${PYTEST_PY:-$HOME/.cache/viasafe-testvenv/bin/python}"; [ -x "$PY" ] || PY=python3
        exec "$PY" -m pytest -q tests "$@" ;;
  help|-h|--help) exec python3 -m potholeds --help ;;
  *) exec python3 -m potholeds "$@" ;;
esac
