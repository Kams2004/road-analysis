#!/bin/bash
# =============================================================
# Server setup: download Kaggle datasets, prepare & train
# Usage: bash setup_server.sh
# Requires: kaggle.json placed in ~/.config/kaggle/kaggle.json
# =============================================================
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$PROJECT_DIR/venv"
KAGGLE="$VENV/bin/kaggle"
PYTHON="$VENV/bin/python"
RAW_DIR="$PROJECT_DIR/pothole_severity_raw"
SEVERITY_DIR="$PROJECT_DIR/pothole_severity"

echo "=== [1/5] Installing dependencies ==="
python3 -m venv "$VENV" --system-site-packages 2>/dev/null || true
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r "$PROJECT_DIR/requirements.txt"
"$VENV/bin/pip" install -q kaggle>=1.6.0

echo "=== [2/5] Setting up Kaggle credentials ==="
mkdir -p ~/.config/kaggle
if [ -f "$PROJECT_DIR/kaggle.json" ]; then
    cp "$PROJECT_DIR/kaggle.json" ~/.config/kaggle/kaggle.json
    chmod 600 ~/.config/kaggle/kaggle.json
    echo "kaggle.json configured."
else
    echo "ERROR: kaggle.json not found in $PROJECT_DIR"
    echo "Place your kaggle.json in the project root and re-run."
    exit 1
fi

echo "=== [3/5] Downloading datasets from Kaggle ==="
mkdir -p "$RAW_DIR"

# Dataset 1: Pothole Severity Classification (~2GB)
if [ ! -d "$RAW_DIR/severity_cls" ] || [ -z "$(ls -A $RAW_DIR/severity_cls 2>/dev/null)" ]; then
    echo "Downloading gracehephzibahm/pothole-severity-classification..."
    "$KAGGLE" datasets download -d gracehephzibahm/pothole-severity-classification \
        -p "$RAW_DIR/severity_cls" --unzip
else
    echo "severity_cls already downloaded, skipping."
fi

# Dataset 2: IIT Goa Pothole Detection & Classification (~1.2GB)
if [ ! -d "$RAW_DIR/iit_goa" ] || [ -z "$(ls -A $RAW_DIR/iit_goa 2>/dev/null)" ]; then
    echo "Downloading srajanchourasia/pothole-dataset..."
    "$KAGGLE" datasets download -d srajanchourasia/pothole-dataset \
        -p "$RAW_DIR/iit_goa" --unzip
else
    echo "iit_goa already downloaded, skipping."
fi

# Dataset 3: Annotated Potholes with Severity Levels
if [ ! -d "$RAW_DIR/annotated_severity" ] || [ -z "$(ls -A $RAW_DIR/annotated_severity 2>/dev/null)" ]; then
    echo "Downloading idanbaru/annotated-potholes-with-severity-levels..."
    "$KAGGLE" datasets download -d idanbaru/annotated-potholes-with-severity-levels \
        -p "$RAW_DIR/annotated_severity" --unzip
else
    echo "annotated_severity already downloaded, skipping."
fi

echo "=== [4/5] Preparing classification dataset ==="
"$PYTHON" "$PROJECT_DIR/prepare_kaggle_severity.py" \
    --raw "$RAW_DIR" \
    --out "$SEVERITY_DIR"

echo "=== [5/5] Training CNN classifier ==="
"$PYTHON" "$PROJECT_DIR/train_pothole_classifier.py" \
    --data "$SEVERITY_DIR" \
    --save "$PROJECT_DIR/model_pothole_classifier.pt" \
    --epochs 30

echo ""
echo "=== DONE ==="
echo "Classifier saved to: $PROJECT_DIR/model_pothole_classifier.pt"
