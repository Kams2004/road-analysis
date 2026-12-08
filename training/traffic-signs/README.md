# VIASafe traffic signs: two-stage detector + sign classifier (CPU training project)

This pipeline is self-contained and trains two models:

1. **Detector**, YOLOv8n with classes `traffic_sign` and `traffic_light`. It is trained on an Open Images V7 subset that
   includes ~18 % hard-negative street images.
2. **Crop classifier**, YOLOv8n-cls. It predicts the exact sign code from [`taxonomy.yaml`](taxonomy.yaml) (43 GTSRB
   classes plus optional DFG / own crops), plus `traffic_light`, `unknown_sign` and **`not_a_sign`**. `not_a_sign`
   covers people, motorcycles, number plates, billboards, trees, street lights, detector false positives and random
   street patches.

The pipeline calibrates per-class thresholds on the TEST split and packages both models with model cards in the
pothole card format. These cards add per-class thresholds and `taxonomy_version`. Every stage is resumable and sends
e-mails.

```
download -> verify_convert -> train_detector -> build_crops -> train_classifier -> evaluate_calibrate -> package
```
(`build_crops` comes after the detector because `not_a_sign` uses the detector's false positives.)

Everything runs inside Docker (`python:3.11-slim`, CPU torch 2.14.1, ultralytics 8.4.177) with hard caps:
**6 CPUs, 12 GB RAM, no swap**, `nice 19` + idle IO, low CPU weight, OOM-kill priority and restart policy `no`.

## 0. Safety guarantees (shared production server)

* **Own namespace only.** `run.sh` always calls compose with `-p viasafe-signs-train` and refuses any project name
  that does not start with `viasafe-signs-`. The only Docker objects it creates are:
  * the image `viasafe-signs-train:latest`;
  * the container `viasafe-signs-train` (plus short-lived `viasafe-signs-train_signs_run_*` for status/tests);
  * the network `viasafe-signs-train-net`.

  No ports are bound. There is no host networking, no Docker socket in the container and no shared volume.
* **Never touches other processes.** The project never runs `docker compose down`, `--remove-orphans`, `prune`,
  `docker stop $(docker ps -q)`, `pkill`, `killall` or `systemctl`. `./run.sh stop` stops exactly
  `viasafe-signs-train`. The only `docker rm` removes that same exited container before a restart. The pothole
  training, production containers (api, worker, frontend, minio, ...) and the Java jobs are never stopped, restarted
  or modified. A unit test checks `run.sh` / `docker-compose.yml` for these rules.
* **Hard resource caps:**
  * `cpus 6`, `mem_limit 12g` = `memswap_limit 12g` (no swap), `shm_size 2g` (inside the 12 GB);
  * `pids_limit 2048`, `cpu_shares 256`;
  * `nice -n 19` + `ionice -c 3` for every process, torch/OpenMP threads = 6, dataloader workers = 4;
  * `oom_score_adj 1000`: if the host runs out of memory, the kernel kills this container first.
* **The two trainings never compete.** Before `all` or any stage, `run.sh` checks on the host, read-only:
  `docker ps -q --filter name=^/viasafe-pothole-train$`. The names come from `preflight.blocking_containers`.
  The container's preflight **aborts and e-mails you** if that container is still running. Override with
  `--force-concurrent` (not recommended). When the check cannot be done (no docker CLI, not started through
  `run.sh`), the preflight also aborts (`preflight.abort_if_unverifiable`).
* **Preflight resources.** The preflight also aborts (with an e-mail) when host RAM available < **14 GB** or free disk
  < **80 GB**. `./run.sh preflight` runs only the checks.
* **No host changes.** Nothing is installed on the host and files are written as your uid under `WORK_DIR` only.
  With `restart: "no"`, nothing starts by itself after a reboot.

## 1. Install on the server (after the pothole training has finished)

```bash
# from your machine (the .env is the pothole one, copied unchanged: same SMTP_* / NOTIFY_TO names)
rsync -a --exclude work ai/training/traffic-signs/ ulrich@185.182.184.188:~/viasafe-signs/
# on the server
cd ~/viasafe-signs && chmod 600 .env
./run.sh build              # ~5 min, image ~1.9 GB   (BUILD_NET=host ./run.sh build if the bridge network fails)
./run.sh test               # offline unit tests (~10 s, capped at 3 GB)
./run.sh smoke              # synthetic end-to-end run, 1 epoch each, capped at 3 GB / 4 CPUs (~1-2 min)
./run.sh preflight          # RAM / disk / "pothole still running?" check only
./run.sh notify-test        # sends a test mail - check your inbox
./run.sh all                # detached; aborts + e-mails while viasafe-pothole-train is still running
```

E-mail uses the same transport and variables as the pothole project:
* Gmail SMTP `smtp.gmail.com:587` with STARTTLS, `SMTP_USER` / `SMTP_PASSWORD` (app password), `NOTIFY_TO`;
* subject prefix `[VIASafe signs]`.

A failing mail never stops the pipeline. Secrets are never printed. The log is in `work/logs/notifications.log`.

Optional own crops: `rsync -a detections_crops/ server:~/viasafe-signs/work/data/local_crops/`, then
`--set sources.local_crops.enabled=true`.

**Warning:** the current `ai/archive/detections_crops/*` folders contain **full 720x576 / 720x288 dashcam frames
with the old model's box and label drawn in**, not crops. Their labels are old-model predictions; for example a
"stop" is a truck sticker. They are skipped automatically: images larger than `max_side_px: 400` are counted as
"skipped_full_frames" in `crops_report.json`. Re-export real crops cut with 15 % padding before using them.

## 2. Run

| command | what it does |
|---|---|
| `./run.sh all` | run or resume everything (detached) |
| `./run.sh logs` | follow the log (Ctrl-C only stops following) |
| `./run.sh status` | stage table |
| `./run.sh stop` | SIGTERM to `viasafe-signs-train` only; resume later with `./run.sh all` |

Single stages: `./run.sh download | verify_convert | train_detector | build_crops | train_classifier |
evaluate_calibrate | package`.

Options:
* `--set detector.epochs=40` (any config key), `--no-mail`, `--force`, `--skip-preflight`, `--force-concurrent`;
* `FG=1` for foreground, `CPUS=4 MEM=10g` for lower caps, `WORK_DIR=/data/signs` for another disk.

To redo a stage and everything after it, use `./run.sh reset build_crops [--purge]`.

Downloads resume in two ways:
* HTTP range from `.part` files;
* Open Images images are written atomically, so a restart only fetches the missing ones.

Training resumes from `last.pt`.

## 3. Code layout

```
traffic-signs/
├── run.sh  docker-compose.yml  Dockerfile  entrypoint.sh  requirements.txt  .env(.example)
├── config.yaml                 every tunable: sources/licences, caps, imgsz, epochs, thresholds targets, preflight
├── taxonomy.yaml               sign codes (FR/EN/family) + source mappings (GTSRB id, DFG code, folder, OI class)
├── signs/
│   ├── pipeline.py             orchestrator: stages, state, CLI, smoke run (synthetic data over local HTTP)
│   ├── common/                 core.py (config, paths, logging, JSON), notify.py (Gmail SMTP), state.py (state
│   │                           file + lock), preflight.py (RAM/disk/pothole-container check), training.py
│   │                           (ultralytics runner, resume, progress e-mails)
│   ├── data/                   download.py (resumable HTTP, zip/tar extraction, GTSRB/DFG archives),
│   │                           openimages.py (MIDs, CSV filtering, balanced selection + negatives, image fetch),
│   │                           verify_convert.py (detector YOLO dataset), taxonomy.py, synthetic.py
│   ├── detection/              train_detector.py, hard_negatives.py (false positives -> not_a_sign),
│   │                           evaluate.py (test mAP per class, false positives by category)
│   ├── classification/         cropping.py (API crop rule), sources.py (GTSRB / DFG / local readers),
│   │                           build_crops.py (crop dataset, not_a_sign, caps/oversampling), train_classifier.py,
│   │                           evaluate.py (top-1/top-5, per-class P/R, confusion matrix)
│   ├── evaluation/             calibrate.py (stage evaluate_calibrate: thresholds + two-stage), policy.py
│   ├── packaging/              package.py (cards, install/vN, tar.gz, final e-mail)
│   └── inference/              predict.py (image / folder / video)
└── tests/                      common/ data/ detection/ classification/ evaluation/ packaging/ (mirrors signs/)
```

| I want to... | edit |
|---|---|
| add or rename a sign, change FR/EN names, map a new crop folder | `taxonomy.yaml` |
| change image caps, epochs, imgsz, augmentations, negative share | `config.yaml` |
| change how Open Images images are chosen | `signs/data/openimages.py` (`select_images`) |
| change the crop rule (must stay identical to the API) | `signs/classification/cropping.py` |
| change the `not_a_sign` mix | `config.yaml` `crops.not_a_sign`, `signs/classification/build_crops.py` |
| change how thresholds are calibrated / the decision rule | `signs/evaluation/calibrate.py`, `policy.py` |
| change the card format | `signs/packaging/package.py` (`make_card`) |

The work dir keeps detection and classification outputs apart:

| path | content |
|---|---|
| `data/raw/` | downloads |
| `data/yolo/` | detector dataset |
| `data/crops/` | classifier dataset |
| `runs/detector/`, `runs/classifier/` | ultralytics runs |
| `runs/eval/` | `evaluation.json`, `classifier_confusion_matrix.png/.csv`, `candidates.json` |
| `models/` | versioned weights + cards, `install/vN/`, `signs_models_vN.tar.gz` |
| `logs/`, `state/` | logs and pipeline state |

### Adding a Cameroon-specific sign later
1. Add the code under `signs:` in `taxonomy.yaml` (`fr`, `en`, `family`) and bump `version`.
2. Put at least 20 real crops (box + 15 % padding) in `work/data/local_crops/<folder>/` and add `<folder>: <code>`
   under `mappings.local`. Enable `sources.local_crops`.
3. Run `./run.sh reset build_crops --purge && ./run.sh all`. Only the classifier is retrained, because the detector
   already finds any sign as `traffic_sign`. The new card carries the new `taxonomy_version`.

### Own data (v2: the models are continued on VIASafe's own videos)

Three sources read what the validators decided on the platform (`signs/data/own.py`); `config.yaml` enables them:

| source | what | used for |
|---|---|---|
| `own_frames` | frames box-reviewed in Label Studio: boxes `traffic_sign` / `traffic_light`, no box = a false alarm of the detector on our cameras | detector (training copies of the frames with a sign: `repeat_positive_train`) |
| `own_crops` | the crop of every reviewed detection: validated -> a sign whose class is in `work/data/own/labels.json` (checked by eye - the stored class is the old classifier's guess), rejected by a person -> `not_a_sign` | classifier |
| `synthetic` | the kit's own sign drawings (`templates/`, drawn by `scripts/render_templates.py`) pasted on our frames and degraded like a dashcam crop (`signs/data/synth_signs.py`) | classifier: every class can be learned, also those with no real crop yet (90, 110, speed bump ...) |

* **Export** (read-only on the platform): run `own_export.py` (database rows + objects of the `datasets` bucket)
  inside the API container of each instance, then copy the result to `work/data/own/<instance>/`
  (`frames.jsonl`, `frames/`, `crops.jsonl`, `crops/`).
* **Split by video**, never by frame: a recording reviewed on two instances is one video; every frame and crop of
  a video is in the same split. The synthetic crops are in train / val only: the test crops are real.
* **Detector**: `detector.base: signs_det_v1.pt` (copy the detector in service to `work/weights/`) continues it
  instead of starting from `yolov8n.pt`; the Open Images subset is reduced and only keeps it general.
* **Figures on our own test videos** (`signs/evaluation/own_domain.py`, `evaluation.json` -> `own_videos`, the
  final e-mail and both cards): signs named right, rejected objects still called a sign, signs found / false
  boxes per 100 frames - for the new models and, with `calibrate.baseline`, for the ones in service.

## 4. What each stage does

* **download**
  * **Open Images V7.** The pipeline resolves the MIDs at runtime and logs them: Traffic sign `/m/01mqdt`, Traffic
    light `/m/015qff`, Stop sign `/m/02pv19`, Person `/m/01g317`, Motorcycle `/m/04_sv`, Vehicle registration plate
    `/m/01jfm_`, Billboard `/m/01knjb`, Tree `/m/07j7r`, Street light `/m/033rq4`, Car / Truck / Bus.
  * The official bbox CSVs are downloaded resumably:
    * `oidv6-train-annotations-bbox.csv` (2.26 GB);
    * `validation-annotations-bbox.csv` (25 MB);
    * `test-annotations-bbox.csv` (77 MB).

    They are streamed twice. Pass 1 collects the sign/light boxes and which negative objects each image contains.
    Pass 2 collects the negative-object boxes of the selected images.
  * Positives are capped at 9,000 train / 1,200 validation / 1,500 test images. Selection is round robin over
    stop / light / other sign, so rare stop signs are kept.
  * `IsGroupOf` images are dropped (`group_of_policy`).
  * Negative images make up 18 %. They contain people / motorcycles / plates / billboards / trees / street lights /
    vehicles but **no** sign or light box. Rarest category first.
  * Images are fetched from `https://open-images-dataset.s3.amazonaws.com/<subset>/<id>.jpg` with 16 threads.
    A 404 is recorded, not retried forever. The stage fails if more than 3 % are missing.
  * **GTSRB** comes from the official archives on `sid.erda.dk`:
    * `GTSRB_Final_Training_Images.zip` (276 MB);
    * `GTSRB_Final_Test_Images.zip` (89 MB);
    * `GTSRB_Final_Test_GT.zip`.

    Sizes are checked.
  * **DFG** (disabled): `DFG-tsd-annot-json.zip` + `JPEGImages.tar.bz2` (7.5 GB), with safe tar extraction.
* **verify_convert**
  * Opens every image; corrupt images are rejected.
  * Resizes to max side 1280 without writing EXIF.
  * Writes YOLO labels: `0 traffic_sign` (Traffic sign and Stop sign), `1 traffic_light`.
  * Drops boxes whose short side is < 6 px at imgsz 960.
  * Keeps the official splits.
  * Writes `objects.jsonl` (negative-object boxes), the report (box-size histogram) and `rejected.csv`.
* **train_detector**
  * YOLOv8n, imgsz 960, 60 epochs, patience 20, batch 4, workers 4, CPU.
  * **fliplr 0** (no flips at all), mosaic, HSV, scale 0.5, translate 0.1.
  * Progress e-mails at start, every 10 % and at the end.
* **build_crops**
  * Every crop is cut **exactly like the API**: padding 0.15 x box w/h per side, clamped, not squared.
    `crop_pad_ratio` goes into the classifier card.
  * GTSRB: ROI crops. Train/val is split **by track**, so the 30 frames of one sign never straddle splits; the
    official test set is the test split.
  * Open Images GT crops: Traffic light -> `traffic_light`, Stop sign -> `stop`, generic Traffic sign ->
    `unknown_sign` (capped at 1,500).
  * **`not_a_sign`** (3,000 train):
    * 45 % negative-object crops, balanced per category;
    * 35 % detector false positives mined on up to 4,000 train/val images, IoU < 0.1 with every GT box,
      attributed to person / plate / tree ... when inside such a box;
    * 20 % random sign-sized street patches.
  * Balance: max 1,500 per class in train (oversampled up to 300), max 500 in val/test.
  * A class with no val/test crop gets a reported placeholder, which is excluded from the metrics.
* **train_classifier**
  * YOLOv8n-cls, imgsz 96, 40 epochs, patience 10, batch 64.
  * **fliplr 0**, small rotations, RandAugment, erasing 0.2.
* **evaluate_calibrate** (TEST only)
  * Detector:
    * ultralytics val with mAP50 / mAP50-95 / P / R overall and **per class**;
    * per-class `auto_accept` (precision >= 0.95) and `auto_reject` (<= 2 points recall loss).
  * Classifier:
    * top-1 / top-5, per-class precision / recall;
    * confusion matrix as PNG + CSV;
    * **per-class `auto_accept`** (precision of accepted crops >= 0.95; 1.0 = always review);
    * global `auto_accept`;
    * `auto_reject` = **unknown fallback**: top-1 probability below it becomes `unknown_sign` (review);
    * `reject_class: not_a_sign` + `reject_class_threshold` (auto-reject when the classifier is >= 95 % precise
      that it is not a sign).
  * Two-stage on test images: detector -> crop -> classifier -> policy, in modes `automatic` and `assisted`.
  * **False positives by category**: how many people / motorcycles / plates / billboards / trees / street lights /
    cars were detected as signs, how many survive the classifier, and how many are auto-accepted. The same is
    reported for `not_a_sign` test crops. This goes into the e-mail and the card metrics.
* **package**
  * Writes `models/signs_det_vN.pt/.json` and `signs_cls_vN.pt/.json`.
  * Writes `install/vN/`: `model_signs.pt/.json`, `model_signs_classifier.pt/.json`, `INSTALL.md`, `taxonomy.yaml`.
  * Builds `signs_models_vN.tar.gz`.
  * The final e-mail has the metrics and
    `scp ulrich@185.182.184.188:~/viasafe-signs/work/models/signs_models_vN.tar.gz .`
    (the absolute host path is filled in).

Decision rule for one box (`signs/evaluation/policy.py`, also written into the cards):

| condition | decision |
|---|---|
| detector conf < per-class `auto_reject` | auto_reject |
| top-1 `not_a_sign` with p >= `reject_class_threshold` | auto_reject |
| p < `auto_reject` | review as `unknown_sign` |
| top-1 `unknown_sign` | review |
| detector and classifier disagree (light vs sign) | review |
| p >= `per_class[code].auto_accept` | auto_accept |
| otherwise | review |

In `assisted` mode, auto_accept also needs the detector's per-class `auto_accept`.

Local inference:
```bash
./run.sh predict /work/some_folder --det /work/models/signs_det_v1.pt --cls /work/models/signs_cls_v1.pt \
    --out /work/predictions --every 10
```
Each box gets: `det_class`, `det_conf`, `code`, `name_fr` / `name_en` / `family`, `cls_p`, `top5`,
`decision` + `reason`.

## 5. Datasets and licences (also in every card's `datasets[].license_note`)

| source | licence note |
|---|---|
| Open Images V7 | annotations CC BY 4.0 (Google); images listed as CC BY 2.0 (Flickr, per-image author in the official image CSVs) - attribution required, verify before commercial deployment |
| GTSRB | research benchmark (Stallkamp et al. 2011/2012), no explicit licence on the official page - **terms to verify before commercial deployment** |
| DFG (disabled) | **CC BY-NC-SA 4.0, non-commercial**; commercial use needs permission from ViCoS; cite Tabernik & Skocaj 2019. The DFG -> code mapping in `taxonomy.yaml` is deliberately minimal (give_way, stop, speed limits) and must be verified first |
| own crops | VIASafe / CAMTRAD |

## 6. Expected run times on the server (10 vCPU EPYC capped at 6 CPUs, ~44 MB/s)

| stage | estimate |
|---|---|
| download: 2.4 GB CSVs + ~14 k images (~3.5-4.5 GB) + GTSRB 0.37 GB | 15-40 min (CSV filtering 5-10 min) |
| verify_convert (~14 k images) | 5-15 min |
| train_detector (~10.6 k train images @960, batch 4, 60 epochs max) | **~1.5-3.5 h / epoch -> 4-8 days** for 60 epochs (patience 20 often stops earlier) |
| build_crops (incl. detector inference on 4,000 images @960) | 30-60 min |
| train_classifier (~35 k crops @96, 40 epochs) | 1-3 h |
| evaluate_calibrate (~1.8 k test images @960 + ~10 k test crops) | 20-45 min |

The detector progress e-mail at 10 % gives the measured time per epoch and an ETA. If it is too slow:
* `./run.sh reset train_detector --purge` then `./run.sh all --set detector.epochs=40`;
* or `--set detector.imgsz=800`, about 30 % faster, at the cost of small distant signs;
* or `--set sources.openimages.max_images.train=6000` (also reset `download` and `verify_convert`).

Disk: ~11 GB without DFG (+15 GB with DFG). RAM: detector at 960 / batch 4 ~4-6 GB, CSV filtering < 1 GB.

## 7. Development

```bash
python -m pytest -q tests          # offline unit tests (synthetic data, mocked SMTP / docker / HTTP)
python -m signs.pipeline smoke     # end-to-end without Docker (needs torch + ultralytics)
```
