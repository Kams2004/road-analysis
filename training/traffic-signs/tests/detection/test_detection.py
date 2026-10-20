from types import SimpleNamespace

import numpy as np

from signs.detection import hard_negatives as hn
from signs.detection.train_detector import train_args


def test_detector_train_args(cfg):
    a = train_args(cfg)
    assert a["imgsz"] == 960 and a["epochs"] == 60 and a["patience"] == 20 and a["batch"] == 4
    assert a["workers"] == 4 and a["fliplr"] == 0.0 and a["flipud"] == 0.0


class FakeBoxes:
    def __init__(self, xyxy, conf):
        self.xyxy = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(xyxy, float)))
        self.conf = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(conf, float)))

    def __len__(self):
        return len(self.conf.cpu().numpy())


class FakeModel:
    def predict(self, src, **kw):
        return [SimpleNamespace(boxes=FakeBoxes([[10, 10, 30, 30], [100, 100, 120, 130], [200, 10, 210, 20]],
                                                [0.9, 0.6, 0.3]))]


def test_hard_negative_mining_with_categories(tmp_path):
    ds = tmp_path
    (ds / "labels" / "train").mkdir(parents=True)
    (ds / "labels" / "train" / "u1.txt").write_text("0 0.1 0.1 0.1 0.1\n")   # GT at (10,10)-(30,30) in 200x200
    items = [{"uid": "u1", "split": "train", "image": "images/train/u1.jpg", "w": "200", "h": "200"}]
    objects = {"u1": {"objects": [{"label": "Vehicle registration plate", "xyxy": [0.45, 0.45, 0.65, 0.7]}]}}
    c = {"hard_negative_iou": 0.1, "hard_negative_max_per_image": 5, "hard_negative_conf": 0.05}
    res = hn.mine(FakeModel(), items, ds, objects, c, 320)
    cats = [r[5] for r in res["u1"]]
    assert len(res["u1"]) == 2 and cats == ["Vehicle registration plate", "other"]   # GT match excluded
