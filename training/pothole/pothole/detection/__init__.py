"""DETECTION model (YOLOv8n, 1 class `pothole`): finds pothole boxes in a full road image.

  train_detector.py  stage `train_detector` - hyper-parameters from config.yaml `detector:`,
                     outputs <work>/runs/detector/train/weights/{last,best}.pt
  evaluate.py        detector-only TEST metrics (mAP...) + prediction <-> GT matching

Nothing in here knows about crops or the classifier (see pothole.classification).
"""
