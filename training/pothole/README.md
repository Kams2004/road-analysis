# VIASafe pothole detector + crop classifier (CPU training project)

Self-contained pipeline that downloads two public pothole datasets, verifies and converts them, trains a
**YOLOv8n detector** and a **YOLOv8n-cls crop classifier** (pothole / not_pothole) on CPU, calibrates the
auto-accept / auto-reject thresholds on a held-out TEST split and packages both models with JSON model cards
in the format the VIASafe API reads. Every stage is resumable and you get e-mails along the way.

```
download -> verify_convert -> train_detector -> build_crops -> train_classifier -> [train_severity]
         -> evaluate_calibrate -> package
```

Everything runs inside Docker (`python:3.11-slim`, CPU-only torch 2.14.1, ultralytics 8.4.177) with hard caps:
**6 CPUs, 12 GB RAM, no swap**, `nice 19` + idle IO class, low CPU weight, OOM-kill priority, restart policy `no`.
Data, runs and models live on a host volume (`./work` by default), so nothing is lost if the container stops.

## 0. Safety guarantees (shared production server)

* **Own namespace only.** Everything goes through `run.sh`, which always calls compose with the dedicated project
  name `-p viasafe-pothole-train` and refuses to run if the project name is not set to `viasafe-pothole-*`.
  The only Docker objects created are the image `viasafe-pothole-train:latest`, the container
  `viasafe-pothole-train` (plus short-lived `viasafe-pothole-train_pothole_run_*` for status/tests) and the
  network `viasafe-pothole-train-net`. No ports are bound, no host networking, no shared volumes.
* **Never touches other processes.** No `docker compose down`, `--remove-orphans`, `docker system prune`,
  `docker stop $(docker ps -q)`, `pkill`, `killall`, `systemctl` anywhere. `./run.sh stop` stops exactly the
  container named `viasafe-pothole-train`; the only `docker rm` removes that same exited container before a
  restart. Production containers (road-analysis-api-*, frontend, wialon-middleware, minio, ...) and the Java jobs
  are never stopped, restarted, recreated or modified.
* **Hard resource caps** (verified with the cgroup files inside the container): `cpus 6` (cpu.max 600000/100000),
  `mem_limit 12g` = `memswap_limit 12g` (memory.swap.max 0: no swap), `shm_size 2g` (inside the 12 GB),
  `pids_limit 2048`, `cpu_shares 256` (production containers get 4x the CPU weight under contention),
  `nice -n 19` + `ionice -c 3` (idle IO) for every process in the container, torch/OpenMP threads = 6,
  ultralytics dataloader workers = 4.
* **OOM ordering.** `oom_score_adj: 1000`: if the host ever runs out of memory, the kernel kills the training
  container **first**, never a production process. Training then resumes from the last epoch with `./run.sh all`.
* **Preflight.** Before `all` or any stage, the container reads the host's `/proc/meminfo` and the work volume
  and **aborts without starting anything (and e-mails you)** if available RAM < 14 GB or free disk < 80 GB
  (`preflight.*` in `config.yaml`; `./run.sh preflight` runs only the check). It also prints CPUs and load.
* **No host changes.** No apt installs or system changes on the host - everything is inside the image; the host
  only needs Docker + docker compose (v1 `docker-compose` 1.29 or v2 plugin). Files are written as your uid
  (`user: HOST_UID:HOST_GID`) and only under the project folder / `WORK_DIR`. `restart: "no"`: nothing starts by
  itself after a reboot.

## 1. Install on the server

```bash
# from your machine
rsync -a --exclude work --exclude .env ai/training/pothole/ user@server:~/viasafe-pothole/
# on the server
cd ~/viasafe-pothole
cp .env.example .env && chmod 600 .env   # SMTP_USER, SMTP_PASSWORD (Gmail app password), NOTIFY_TO, KAGGLE_*
cp ~/kaggle.json .          # optional alternative to KAGGLE_USERNAME/KAGGLE_KEY in .env (mounted read-only)
./run.sh build              # ~5 min, image ~1.5 GB   (BUILD_NET=host ./run.sh build if the bridge network fails)
./run.sh test               # offline unit tests (~10 s, capped at 3 GB)
./run.sh smoke              # synthetic 20-image end-to-end run, 1 epoch @160 px, capped at 3 GB / 4 CPUs (~1 min)
./run.sh preflight          # RAM / disk / CPU check only
./run.sh notify-test        # sends a test mail - check your inbox before starting the long run
```

Only `pothole/.env` is used (compose `env_file: .env`); secrets are never printed or logged.

**E-mail** is sent through **Gmail SMTP** (`smtp.gmail.com:587`, STARTTLS, login `SMTP_USER` /
`SMTP_PASSWORD`, From = `SMTP_USER`, To = `NOTIFY_TO`, default `SMTP_USER`), as multipart text + HTML.
`SMTP_PASSWORD` must be a Gmail **App password** (Google account > Security > 2-Step Verification > App
passwords). If `notify-test` reports **535 bad credentials**, the app password is wrong/revoked, 2-Step
Verification is off, or `SMTP_USER` is not the address the app password belongs to. Microsoft Graph
(`EMAIL_USER`, `GRAPH_*`) is only an optional fallback used when all four variables are present.
A failing mail never stops the pipeline (permanent errors such as 535 are not retried, transient ones 4 times
with backoff), everything is recorded in `work/logs/notifications.log` (without secrets).

## 2. Run

```bash
./run.sh all          # detached container viasafe-pothole-train; preflight, then runs/resumes every stage
./run.sh logs         # follow (Ctrl-C only stops following)
./run.sh status       # stage table from work/state/pipeline_state.json
./run.sh stop         # SIGTERM to viasafe-pothole-train only -> stage marked "interrupted"; ./run.sh all resumes
```

Stage by stage (each also detached): `./run.sh download`, `verify_convert`, `train_detector`, `build_crops`,
`train_classifier`, `train_severity`, `evaluate_calibrate`, `package`. Options after the command:
`--set detector.epochs=60` (any config key), `--no-mail`, `--force` (re-run a single stage marked done),
`--skip-preflight`. Foreground instead of detached: `FG=1 ./run.sh all`. Lower caps: `CPUS=4 MEM=10g ./run.sh all`.
Data on another disk: `WORK_DIR=/data/pothole ./run.sh all` (use the same `WORK_DIR` for every command).

### Resume after a crash / reboot
Just run `./run.sh all` again. Finished stages are skipped (state file), downloads continue with HTTP range
requests from the `.part` file, extraction skips files already extracted, verification reuses its per-image
cache, training continues from `runs/<model>/train/weights/last.pt` (ultralytics `resume=True`; a finished
checkpoint is detected and never restarted).
To redo a stage and everything after it: `./run.sh reset build_crops` (state only) or add `--purge` to also
delete its outputs (downloads are never purged automatically).

## 3. E-mails you will receive (subject prefix `[VIASafe pothole]`)
pipeline started (or resumed) · download start / 25 / 50 / 75 / 100 % per source (throttled to one mail per 5 min,
100 % always) · downloads complete (sizes, time) · dataset report (counts per source/split, boxes per image,
box-size histogram, rejected files) · detector start, every 10 % of epochs (epoch, mAP50, mAP50-95, P, R,
elapsed, ETA), end · crops built · classifier start/progress/end · evaluation + thresholds · models ready (metrics,
paths, `scp` command) · preflight failure · any stage failure, with the last 40 log lines.

## 4. Outputs (host paths under `work/`)

| path | content |
|---|---|
| `data/raw/<source>/` | archives + `extracted/` |
| `data/yolo/` | YOLO dataset: `images|labels/{train,val,test}`, `spare_negatives/`, `data.yaml`, `manifest.csv`, `report.md/json`, `rejected.csv` |
| `data/crops/` | classifier dataset `{train,val,test}/{pothole,not_pothole}`, `crops.csv`, `crops_report.json` |
| `runs/detector/train/`, `runs/classifier/train/` | ultralytics runs (weights, results.csv, plots) |
| `runs/eval/evaluation.json` | test metrics, calibration, two-stage P/R grid; `candidates.json` raw scores |
| `models/pothole_det_vN.pt/.json`, `models/pothole_cls_vN.pt/.json` | versioned weights + model cards |
| `models/install/vN/` | **ready for the API**: `model_pothole.pt/.json`, `model_pothole_classifier.pt/.json`, `INSTALL.md` |
| `models/pothole_models_vN.tar.gz` | bundle of all of the above + reports |
| `logs/pipeline.log`, `logs/notifications.log`, `state/pipeline_state.json` | logs and state |

### Copy the models to your machine / install in the API
```bash
scp user@server:~/viasafe-pothole/work/models/pothole_models_v1.tar.gz .
tar xzf pothole_models_v1.tar.gz
cp pothole_models_v1/install/model_pothole.pt pothole_models_v1/install/model_pothole.json \\
   pothole_models_v1/install/model_pothole_classifier.pt pothole_models_v1/install/model_pothole_classifier.json ai/models/
# restart the api + worker containers (see INSTALL.md); the API checks the card sha256 against the file
```
The final e-mail contains the exact `scp` command (set `HOST_SSH=user@host` in `.env` to get it right).

Local two-stage inference (image, folder or video sampled every N frames):
```bash
./run.sh predict /work/some_folder --det /work/models/pothole_det_v1.pt --cls /work/models/pothole_cls_v1.pt \
    --out /work/predictions --every 10 [--mode assisted]
# or outside Docker: python -m pothole.inference.predict video.mp4 --det ... --cls ...
```
Each box gets `det_conf`, `cls_p` and a decision `auto_accept | review | auto_reject`, drawn on the output and
saved to JSON.

## 5. What each stage does

* **download** - Kaggle `sovitrath/road-pothole-images-for-pothole-detection` (9.47 GB zip, via the Kaggle REST
  API with HTTP range resume) and HRP4K from Zenodo record 17522874 (`HRP4K.zip`, 8.66 GB, md5 checked; size/md5
  re-read from the Zenodo API). Toggle sources with `sources.<name>.enabled` in `config.yaml`.
* **verify_convert** - opens every image (truncated/corrupt dropped), parses the SA annotations
  (`train_df.csv`: `image_id,num_potholes,x,y,w,h`, top-left pixel boxes, plus the `*Annotation*.txt` files if
  present; the x/y convention is auto-checked against the image size), HRP4K YOLO labels (empty label =
  background image, orphan labels reported), validates boxes (inside the image ±2 %, non-empty, >= 3 px after
  resize), removes near-duplicates across sources (256-bit dHash, Hamming <= 10), resizes to max side 1280,
  splits 70/15/15 **by groups of consecutive frame numbers** (GoPro/dashcam sequences never straddle splits),
  stratified per source and per positive/background, and keeps ~15 % background images per split (the other
  negatives are kept as `spare_negatives` for the classifier).
* **train_detector** - YOLOv8n from `yolov8n.pt`, CPU, imgsz 640, 100 epochs, patience 20, batch 8, workers 4,
  cache off, road-friendly augmentation (HSV, horizontal flip only, mosaic, scale 0.5, translate 0.1, no
  rotation/perspective/vertical flip). Torch threads are capped to 6 (ultralytics would otherwise use
  `min(8, host_cpus-1)`).
* **build_crops** - positives = GT boxes; negatives = random pothole-shaped boxes on background images (road
  region) + hard negatives = detector false positives on train/val at conf 0.05 with IoU < 0.1 to every GT (at
  most 50 % of the negatives); balanced per split; crops cut **exactly like the API** (padding
  `crop_pad_ratio` x box width/height per side, clipped, not squared; written to the classifier card).
* **train_classifier** - YOLOv8n-cls, imgsz 224, 30 epochs, patience 10. Classes `not_pothole`, `pothole`.
* **train_severity** (optional, disabled) - set `severity.enabled: true` and `severity.path` to a folder with
  class sub-folders (`minor/ moderate/ severe/`, auto split 70/15/15) or `train/ val/` sub-folders, e.g. copy it
  into `work/data/severity_src` and set `severity.path: data/severity_src`. Note: the local
  `ai/archive/pothole_severity_raw` folder contains only unlabelled scene PNGs + a video - it must be
  labelled into class folders first.
* **evaluate_calibrate** - on TEST only: detector mAP50 / mAP50-95 / P / R; classifier accuracy / P / R / F1 on
  test crops; then the real two-stage pipeline on test images (incl. spare negatives, i.e. a conservative
  negative rate): detector at conf 0.05 -> API-identical crops -> classifier. Thresholds:
  * detector `auto_reject` (confidence) and classifier `auto_reject` (P(pothole), applied as `<=` like the API)
    together lose at most 2 percentage points of the reachable recall;
  * classifier `auto_accept` = smallest P(pothole) whose auto-accepted set (and every stricter one) has
    precision >= 0.95 (needs >= 20 accepted test boxes, otherwise 1.0 = never auto-accept);
  * detector `auto_accept` = same rule on detector confidence alone (used by the API's *assisted* mode and when
    no classifier is installed).
  The result is reported for both API modes (`automatic`, `assisted`) and as a P/R grid.
* **package** - `models/pothole_{det,cls}_vN.pt` + cards, the `install/` folder and the tar.gz bundle.

Model card (shared with the backend):
```json
{"model_type": "detector|classifier", "name": "pothole_det|pothole_cls", "version": "v1", "created_at": "ISO",
 "framework": "ultralytics 8.4.177", "base": "yolov8n.pt|yolov8n-cls.pt",
 "classes": ["pothole"] | ["not_pothole", "pothole"], "imgsz": 640|224,
 "datasets": [{"name", "source", "license_note", "images"}], "metrics": {...},
 "thresholds": {"auto_accept": 0.0, "auto_reject": 0.0, "target_precision": 0.95}, "sha256": "...",
 "crop_pad_ratio": 0.15  /* classifier card only */}
```

## 6. Expected run times on the server (10 vCPU EPYC, capped at 6 CPUs, 44 MB/s)

| stage | estimate |
|---|---|
| download (~18 GB) + extraction | 15-40 min |
| verify_convert (~10 k images, 4K JPEG decode) | 15-30 min |
| train_detector (~3.5 k train images @640, 100 epochs max) | ~15-30 min/epoch -> **1-3 days** (early stop often at 60-80 epochs) |
| build_crops (detector inference on train/val) | 10-20 min |
| train_classifier (~15-20 k crops @224, 30 epochs) | 2-5 h |
| evaluate_calibrate + package | 15-30 min |

The first progress mail of the detector gives the measured time per epoch and an ETA. If it is too slow:
`./run.sh reset train_detector --purge` then `./run.sh all --set detector.epochs=60`, or train at
`detector.imgsz=512` (smaller potholes suffer).

Disk: ~18 GB archives + ~20 GB extracted + ~3 GB converted (set `download.delete_archives_after_extract: true`
to save 18 GB). RAM: detector training ~3-5 GB with 4 workers (12 GB cap leaves margin).

## 7. Code layout (which file to edit for what)

The **detection** model and the **classification** model live in separate sub-packages; everything they share
is in `common/`. The import name stays `pothole` (`python -m pothole.pipeline ...`).

```
pothole/                         python package
  pipeline.py                    stage registry (STAGES, order = on-disk contract), CLI: all/status/reset/smoke
  common/                        shared infrastructure, no model-specific code
    config.py                    config.yaml loading, --set overrides, path(cfg, "runs_dir") resolution
    log.py  utils.py             logging + log tail for mails / atomic JSON, CPU thread caps, formatting
    state.py                     work/state/pipeline_state.json + run lock
    preflight.py                 RAM / disk / load check before a run
    notify.py                    e-mails (Gmail SMTP, optional Graph fallback)
    training.py                  generic resumable ultralytics trainer + progress mails (used by both models)
    boxes.py                     IoU, YOLO label reading
  data/                          datasets (shared by both models)
    download.py                  stage download
    verify_convert.py            stage verify_convert -> work/data/yolo
    synthetic.py                 synthetic images for smoke + tests
  detection/                     DETECTION model (YOLOv8n, boxes)
    train_detector.py            stage train_detector -> work/runs/detector  (args from config `detector:`)
    evaluate.py                  detector TEST metrics, prediction <-> GT matching
  classification/                CLASSIFICATION model (YOLOv8n-cls, pothole / not_pothole on a crop)
    cropping.py                  crop_box / padded_crop - must match the API crop rule
    build_crops.py               stage build_crops -> work/data/crops
    train_classifier.py          stage train_classifier -> work/runs/classifier (args from config `classifier:`)
    severity.py                  optional stage train_severity -> work/runs/severity
    evaluate.py                  classifier TEST metrics on crops
  evaluation/                    both models together
    evaluate_calibrate.py        stage evaluate_calibrate -> work/runs/eval/evaluation.json
    calibration.py               pure threshold maths
    policy.py                    auto_accept / review / auto_reject - mirror of the API's ai_validation
  packaging/package.py           stage package -> work/models (cards, install/vN, tar.gz, .last_package.json)
  inference/predict.py           two-stage predict CLI (./run.sh predict)
tests/                           same split: common/ data/ detection/ classification/ evaluation/ packaging/,
                                 test_pipeline_state.py, test_compat.py (stage names, config keys, work-dir layout)
```

| I want to change ... | edit |
|---|---|
| detector hyper-parameters / augmentation | `config.yaml` `detector:`; new ultralytics arg -> `AUG_KEYS` in `detection/train_detector.py` |
| detector metrics / evaluation | `detection/evaluate.py` |
| classifier hyper-parameters | `config.yaml` `classifier:`; arg mapping in `classification/train_classifier.py` |
| how classifier training crops are made (negatives, hard negatives) | `classification/build_crops.py`, `config.yaml` `crops:` |
| crop padding rule (must stay identical to the API) | `classification/cropping.py` + the API's `crop_box` |
| severity model | `classification/severity.py`, `config.yaml` `severity:` |
| threshold calibration | `evaluation/calibration.py`, `config.yaml` `calibrate:` |
| decision rules (must mirror the API) | `evaluation/policy.py` |
| model card / install folder | `packaging/package.py` |
| datasets / conversion / split | `data/download.py`, `data/verify_convert.py`, `config.yaml` `sources:` `convert:` |
| resume / progress mails of any training | `common/training.py` |
| e-mails, preflight, state file | `common/notify.py`, `common/preflight.py`, `common/state.py` |

Never rename or reorder stages, rename config keys or change work-dir paths: a running or interrupted server
resumes from them (`tests/test_compat.py` guards this).

### Development

```bash
python -m pytest -q tests                      # offline unit tests (synthetic data, mocked HTTP/SMTP/Graph)
python -m pothole.pipeline smoke               # end-to-end without Docker (needs torch + ultralytics)
```

### Updating the code on a server that is already training
The code is bind-mounted into the container (`./pothole`, `./tests`, `config.yaml`), so copy code only and never
`work/` or `.env`. Training resumes from `work/runs/detector/train/weights/last.pt` (at most the current epoch
is lost); preferably update after the detector has finished.
```bash
# on the server
./run.sh stop                                   # stage marked "interrupted"
# from your machine: code only (--delete removes moved/old .py files; work/, .env, kaggle.json untouched)
rsync -a --delete ai/training/pothole/pothole/ user@server:~/viasafe-pothole/pothole/
rsync -a --delete ai/training/pothole/tests/   user@server:~/viasafe-pothole/tests/
rsync -a ai/training/pothole/{run.sh,entrypoint.sh,Dockerfile,docker-compose.yml,requirements.txt,README.md,.dockerignore,.gitignore} \
      user@server:~/viasafe-pothole/
# config.yaml is deliberately not copied (keeps the server's settings; the resumed detector uses the
# arguments stored in last.pt anyway)
# on the server
./run.sh build && ./run.sh test && ./run.sh status   # status must still show the old stage table
./run.sh all                                    # resumes at train_detector from last.pt
```

Licences: Kaggle SA dataset - listed CC0 on Kaggle, original work by Nienaber, Booysen & Kroon (Stellenbosch,
2015), cite it. HRP4K - CC BY 4.0, attribution required. Both notes are written into every model card.

## 7. Config overlays and fine-tuning on Cameroon dashcam frames

`--config FILE` accepts an **overlay**: a YAML file starting with `extends: ../config.yaml` that only lists the keys
it changes (deep-merged; `--set` still applies on top). `overlays/finetune_cameroon.yaml` fine-tunes the detector
from the **old production detector** on the public datasets + Cameroon frames reviewed with
`ai/training/pothole-dataset` (scan -> extract -> prelabel -> Label Studio -> export). It writes next to the v1
run in the same `WORK_DIR` (own `data/yolo_ft_cm`, `runs_ft_cm`, `models_ft_cm`, state file) and reuses the public
archives already downloaded in `data/raw/`.

Source options used by the overlay (available to every source):
* `group_regex` - regex on the image stem; its first group is the leakage group. Kit frames are named
  `<video>__z003__t00123500` (zone 3) / `<video>__n001__t...` (clean-road negative), so
  `'^(.+?__[zn]\d+)__t\d+'` keeps every frame of a zone in the same split.
* `oversample: N` - N-1 extra copies of the source's **train** images (+labels), written after de-duplication and
  splitting (never in val/test, not in `manifest.csv`, counted in `report.json` `oversampled_train_copies`).
Detector keys accepted in addition to the base ones: `multi_scale`, `lr0`, `lrf`, `warmup_epochs`, `cos_lr`, `freeze`.

```bash
# from your machine: code + the exported Cameroon dataset + the old detector weights
rsync -a --exclude work --exclude .env ai/training/pothole/ user@server:~/viasafe-pothole/
rsync -a ai/training/pothole-dataset/work/export/cameroon/ user@server:~/viasafe-pothole/work/data/cameroon_src/
rsync -a ai/models/backup-before-v1/model_pothole.pt user@server:~/viasafe-pothole/work/weights/model_pothole_old.pt
# on the server (same WORK_DIR as the v1 run)
cd ~/viasafe-pothole && ./run.sh test
C=/project/overlays/finetune_cameroon.yaml
./run.sh download --config $C           # public sources: cached; cameroon: copied into data/raw/cameroon
./run.sh verify_convert --config $C     # report: work/data/yolo_ft_cm/report.md (check the cameroon counts)
./run.sh train_detector --config $C     # 25 epochs max, patience 8 - follow with ./run.sh logs
./run.sh status --config $C
```
Then either `./run.sh all --config $C` (crops + classifier + calibration + package -> `models_ft_cm/install/`) or
only compare the new detector (`runs_ft_cm/detector/train/weights/best.pt`) with the old one on the Cameroon videos
with `pothole-dataset`'s `scan --det ...`.

## 8. Training on a machine with an NVIDIA GPU

`resources.device: auto` (default) trains and evaluates on the first CUDA GPU when torch sees one, else on the
CPU (the server: unchanged). On a workstation, outside Docker:

```bash
uv venv -p 3.12 ~/.venvs/viasafe-train
# Pascal cards (GTX 10xx, compute 6.1) need the CUDA 12.6 build: the CUDA 13 builds dropped them
VIRTUAL_ENV=~/.venvs/viasafe-train uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
VIRTUAL_ENV=~/.venvs/viasafe-train uv pip install -r requirements.txt
~/.venvs/viasafe-train/bin/python -m pothole <stage> --config overlays/gpu_laptop.yaml
```

`overlays/gpu_laptop.yaml`: GPU 0, batch 16, preflight floors for a 14 GB machine.
