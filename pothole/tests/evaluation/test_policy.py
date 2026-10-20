from pothole.evaluation.policy import decide


def test_decide_mirrors_backend():
    d, c = {"auto_reject": 0.1, "auto_accept": 0.8}, {"auto_reject": 0.3, "auto_accept": 0.9}
    assert decide(0.05, 0.99, d, c) == "auto_reject"
    assert decide(0.5, 0.3, d, c) == "auto_reject"          # <= auto_reject (inclusive, as the API)
    assert decide(0.5, 0.95, d, c) == "auto_accept"
    assert decide(0.5, 0.5, d, c) == "review"
    # assisted: accept needs detector >= detector_accept too; disagreement -> review
    assert decide(0.5, 0.95, d, c, "assisted") == "review"
    assert decide(0.85, 0.95, d, c, "assisted") == "auto_accept"
    assert decide(0.85, 0.2, d, c, "assisted") == "review"
    assert decide(0.5, 0.2, d, c, "assisted") == "auto_reject"
    assert decide(0.85, None, d, c) == "auto_accept" and decide(0.5, None, d, c) == "review"
