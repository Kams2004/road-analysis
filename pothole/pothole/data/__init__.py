"""Datasets (shared by both models).

  download.py        stage `download`       - resumable HTTP / Kaggle downloads + safe extraction -> <work>/data/raw
  verify_convert.py  stage `verify_convert` - verify, de-duplicate, convert to YOLO, split -> <work>/data/yolo
  synthetic.py       tiny synthetic road images for `smoke` and the tests
"""
