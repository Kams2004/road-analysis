"""Two-stage (detector + classifier) evaluation and threshold calibration.

  evaluate_calibrate.py  stage `evaluate_calibrate` - runs both models on TEST -> <work>/runs/eval/evaluation.json
  calibration.py         pure threshold maths (target precision / max recall loss)
  policy.py              auto_accept / review / auto_reject rules - MIRROR of the API's ai_validation
"""
