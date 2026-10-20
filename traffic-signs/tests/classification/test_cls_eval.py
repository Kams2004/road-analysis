import numpy as np

from signs.classification import evaluate as ce

NAMES = ["keep_left", "keep_right", "not_a_sign", "stop"]


def test_metrics_top5_and_confusion(tmp_path):
    P = np.array([[0.7, 0.2, 0.05, 0.05], [0.6, 0.3, 0.05, 0.05], [0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.2, 0.6]])
    y = np.array([0, 1, 2, 3])
    m = ce.classification_metrics(P, y, NAMES)
    assert m["top1_acc"] == 0.75 and m["top5_acc"] == 1.0
    assert m["per_class"]["keep_right"]["recall"] == 0.0 and m["per_class"]["keep_left"]["precision"] == 0.5
    assert m["confusion_matrix"][1][0] == 1          # keep_right predicted as keep_left
    ce.save_confusion(m["confusion_matrix"], NAMES, tmp_path / "cm.png", tmp_path / "cm.csv")
    assert (tmp_path / "cm.csv").read_text().startswith("true\\pred,keep_left")
    assert (tmp_path / "cm.png").exists() and (tmp_path / "cm.png").stat().st_size > 1000


def test_not_a_sign_confusions():
    P = np.array([[0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.1, 0.7], [0.8, 0.1, 0.05, 0.05], [0.1, 0.1, 0.1, 0.7]])
    y = np.array([2, 2, 2, 3])
    out = ce.not_a_sign_confusions(P, y, ["Person", "Vehicle registration plate", "Tree", ""], NAMES)
    assert out["Person"]["predicted_as_sign"] == 0
    assert out["Vehicle registration plate"] == {"n": 1, "predicted_as_sign": 1, "rate": 1.0,
                                                 "top_confusions": {"stop": 1}}
    assert out["Tree"]["top_confusions"] == {"keep_left": 1}


def test_list_test_crops_skips_placeholders(tmp_path):
    from PIL import Image
    for c in NAMES:
        (tmp_path / "test" / c).mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(tmp_path / "test" / c / "a.jpg")
    Image.new("RGB", (8, 8)).save(tmp_path / "test" / "stop" / "placeholder_x.jpg")
    (tmp_path / "crops.csv").write_text("split,cls,kind,category,file,source\ntest,not_a_sign,objects,Tree,a.jpg,oi\n")
    files, y, cats = ce.list_test_crops(tmp_path, NAMES)
    assert len(files) == 4 and y.tolist() == [0, 1, 2, 3] and "Tree" in cats
