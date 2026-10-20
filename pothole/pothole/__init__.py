"""VIASafe pothole detector + crop classifier training pipeline.

Two separate models, two separate sub-packages:
  detection/       DETECTION model (YOLOv8n): pothole boxes in a road image
  classification/  CLASSIFICATION model (YOLOv8n-cls): pothole / not_pothole on a crop around a box (+ severity)
Around them: common/ (config, logging, state, preflight, e-mail, generic trainer), data/ (download, convert),
evaluation/ (two-stage calibration + API decision policy), packaging/ (model cards, install bundle),
inference/ (two-stage predict) and pipeline.py (stage registry / CLI, `python -m pothole.pipeline`).
"""
__version__ = "1.0.0"
