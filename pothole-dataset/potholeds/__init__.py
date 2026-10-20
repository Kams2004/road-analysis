"""VIASafe pothole dataset-enrichment kit (Cameroon dashcam videos -> reviewed YOLO dataset).

Commands (python -m potholeds <command> --help):
  scan VIDEO...     old detector + classifier on sampled frames, OSD GPS, degraded zones, HTML report
  extract           frames from degraded zones (+ ~20 % clean-road negatives), deduplicated
  prelabel          YOLO txt + Label Studio import JSON (predictions) for the extracted frames
  export            Label Studio export (JSON or YOLO) -> group-split YOLO dataset for model-training/pothole
  platform          optional: pull validated / rejected pothole crops from the VIASafe API
  labelstudio       up | down | status | logs | setup  (Label Studio in Docker)

Pure modules (no cv2 / ultralytics): osd.parse, osd.track, detect.rules, scan.zones, frames.dedup,
labels.convert, export.split. Model inference runs in the road-analysis-api_api Docker image.
"""
__version__ = "1.0.0"
