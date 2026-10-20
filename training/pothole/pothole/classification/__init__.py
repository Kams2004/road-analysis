"""CLASSIFICATION model (YOLOv8n-cls, classes not_pothole / pothole): second opinion on a crop around a box.

  cropping.py          crop_box / padded_crop - MUST stay identical to the API's crop rule (card crop_pad_ratio)
  build_crops.py       stage `build_crops`      - GT crops, random road patches, detector hard negatives
                       -> <work>/data/crops/{train,val,test}/{pothole,not_pothole}
  train_classifier.py  stage `train_classifier` - config.yaml `classifier:` -> <work>/runs/classifier
  severity.py          stage `train_severity`   - optional severity classifier (config.yaml `severity:`)
  evaluate.py          classifier-only TEST metrics on crops, P(pothole) helper

It only uses the detector's trained weights as an input (hard negatives); detector code is in pothole.detection.
"""
