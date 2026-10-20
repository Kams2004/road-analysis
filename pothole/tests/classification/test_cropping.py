from PIL import Image

from pothole.classification.cropping import crop_box, padded_crop


def test_crop_matches_backend_rule():
    # backend: px = round(r*(x2-x1)), py = round(r*(y2-y1)) around int box, clipped
    assert crop_box(10.7, 20.2, 110.9, 60.0, 1000, 1000, 0.15) == (0, 14, 125, 66)
    assert crop_box(950, 980, 1000, 1000, 1000, 1000, 0.2) == (940, 976, 1000, 1000)
    im = Image.new("RGB", (200, 100))
    assert padded_crop(im, (50, 40, 150, 60), 0.1).size == (120, 24)
