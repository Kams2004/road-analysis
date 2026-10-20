# VIASafe pothole dataset-enrichment kit (Cameroon dashcam videos)

Turns CAMTRACK dashcam videos into a **reviewed YOLO dataset** that fine-tunes the pothole detector on the roads it
actually sees (large, close potholes that the trained detector v1 misses):

```
scan VIDEO...  ->  extract  ->  prelabel  ->  Label Studio (human review)  ->  export  ->  model-training/pothole
(zones + map)      (frames)     (YOLO + LS    (correct boxes, export JSON)     (group      (overlays/finetune_cameroon.yaml)
                                 predictions)                                   split)
```

Models used for scanning / pre-labelling = the **official pipeline**: OLD detector
`api/models/backup-before-v1/model_pothole.pt` (YOLOv8s, imgsz 640, no card) + crop classifier v1
`api/models/model_pothole_classifier.pt` (card: `crop_pad_ratio` 0.15, reject P <= 0.0738), with the platform rules:
* **road rule**: box centre y >= 0.45 H
* **size rules**: width <= 0.40 W, area <= 0.12 W.H, edge-touching boxes wider than 0.25 W dropped
* **classifier**: P(pothole) > 0.0738 (card `thresholds.auto_reject`, applied as `<=` = reject like the API)

A box passing all rules is **kept**.

## Layout

```
pothole-dataset/
  run.sh                     ./run.sh <command> == python3 -m potholeds <command>;  ./run.sh test
  potholeds/
    __main__.py              CLI (scan, rezone, report, extract, prelabel, export, platform, platform-pull, platform-push, labelstudio, all)
    common/                  paths + naming, JSON/CSV io, video reader, Docker re-exec
    osd/parse.py             OSD text parsing (adapted copy of api/app/services/osd_parser.py, pure)
    osd/track.py             GPS track: outlier rejection + time interpolation (pure)
    osd/reader.py            PaddleOCR on the OSD ROIs (API image)
    detect/rules.py          road / size / classifier rules, API-identical crop box (pure)
    detect/models.py         old detector + classifier v1 (ultralytics)
    scan/zones.py            sliding-window degraded zones, merging, clean segments (pure)
    scan/scanner.py          per-video scan, OSD/road precheck, thumbnails
    report/build.py          zones.csv, zones.geojson, report.html (Leaflet map)
    frames/dedup.py          256-bit dHash of the road area + near-duplicate filter (pure, numpy)
    frames/extract.py        zone frames + clean-road negatives -> JPG + frames.csv
    labels/convert.py        YOLO <-> Label Studio coordinates, LS prediction JSON (pure)
    labels/prelabel.py       YOLO txt + Label Studio import JSON
    labels/ls_api.py         optional: create the LS project / storage / import through the API
    export/split.py          group (video+zone) split, stratified pos/neg (pure)
    export/ls_export.py      LS JSON / YOLO export -> split YOLO dataset
    export/platform.py       optional: validated / rejected crops from the VIASafe API (legacy endpoints)
    export/platform_pull.py  platform-pull / platform-push: the platform's live training data <-> Label Studio
  labelstudio/label_config.xml, labelstudio/labelstudio.sh
  tests/                     pure-function tests (no ultralytics / cv2 / PIL needed)
  work/                      everything produced (git-ignored)
```

## Requirements / resource caps

* Host: `python3` (3.12, numpy; `cv2` optional - `extract` and `rezone` run on the host when it is importable),
  Docker, ffmpeg not required.
* Inference (`scan`, `prelabel`, and `extract` without host cv2) runs in **`road-analysis-api_api:latest`**
  (ultralytics 8.3, torch 2.3 CPU, cv2, PaddleOCR 2.8) with `--cpus 4 -m 4g --memory-swap 4g`, as your uid, the
  container is named `potholeds-job` (a second job is refused while one runs). Input files are bind-mounted
  read-only at their own path, the work dir read-write. Override: `POTHOLEDS_CPUS`, `POTHOLEDS_MEM`,
  `POTHOLEDS_IMAGE`.
* OCR: PaddleOCR from the API image (PP-OCRv3 det + PP-OCRv4 rec, ~16 MB downloaded once into
  `work/cache/home/.paddleocr`), 2 threads, ~0.1 s per read; the GPS ROI is read every 2 s (`--ocr-every`) and the
  track is interpolated in between (`osd/track.py`, outliers > 40 m/s rejected). Speed misreads are median-filtered.
* Measured cost on this laptop: ~0.4 s per analysed frame (detector ~0.29 s, OCR ~0.1 s amortised, decode 0.01 s).
  Torch and Paddle share the CPU quota with `OMP_WAIT_POLICY=PASSIVE` (without it OpenMP spin-waiting made it 8x
  slower).

## 1. scan

```bash
./run.sh scan "../../api/LTTR 458 AV_24_04 (2).mp4" ~/Downloads/LT-183-GO_3.mp4 ~/Downloads/lv_0_*.mp4
# options: --step 1.0 (s between frames)  --ocr-every 2  --no-ocr  --force  --start S --seconds N
#          --det/--cls/--det-imgsz/--conf, rules --road-ymin --max-w --max-area --edge-max-w --cls-reject
#          zones --window 10 --min-hits 3 --min-ratio 0.25 --merge-gap 6 --min-zone 2
./run.sh rezone --min-hits 4 --min-ratio 0.3      # recompute zones from the saved timelines (no inference)
```

Per video (`work/scan/<video_id>/`, id = slug of the file name + hash of name/size, so copies of the same file
share it):
* **precheck** on 8 frames spread over the video: portrait videos are skipped at once (phone screen recordings);
  videos without a CAMTRACK OSD (GPS / speed / date text) on at least half of the probes are skipped (an indoor
  fashion clip passed the road-likeness heuristic 7/8, so the OSD is the decisive test); OSD videos with almost no
  road-like frame (camera covered, garage) are skipped too. Non-CAMTRACK road videos: `--force`.
  720x288 field recordings (LT-183, 48 fps) are stretched to 720x576.
* `timeline.jsonl`: one line per analysed frame - every detector box (conf, P, decision: kept / off_road /
  too_wide / too_big / edge_wide / low_p), OCR text, lat/lon (`gps_src` fix / interp / hold), speed.
* **zones**: a 10 s window centred on every frame is *degraded* when it has >= 3 frames with a kept box and
  hit frames / frames >= 0.25; degraded windows are merged (gap <= 6 s), trimmed to the first/last hit frame,
  zones < 2 s dropped. Per zone: start/end time, GPS start/end + path, frames, hit frames, boxes, mean/max P,
  boxes/min, mean speed, **score = hit_ratio x mean P**, 3 thumbnails (boxes drawn: green P >= 0.5, orange kept,
  grey rejected with the rule name).
* **clean segments** (negative candidates): >= 6 s without any on-road detector box, >= 8 s from zones and
  detections, vehicle moving (speed >= 5 km/h when known).

Across all scanned videos (`work/scan/`): `zones.csv`, `zones.geojson` (LineString per zone, Point when the
vehicle did not move; open in geojson.io / QGIS) and `report.html` (video table, hit sparkline per video, zone table
with thumbnails, Leaflet map with the GPS track and zones coloured by score; Leaflet 1.9.4 from unpkg + OSM tiles,
the page still works offline without the map).

## 2. extract

```bash
./run.sh extract            # --every 1.5 --pad 1 --neg-fraction 0.2 --neg-every 4 --max-dist 24 --max-per-zone 40
```
* zone frames every 1.5 s from 1 s before to 1 s after each zone (at most 40 per zone, spread evenly);
* near-duplicates dropped: 256-bit dHash of the road part of the frame (rows below 40 %, so the OSD clock does
  not count) within Hamming 24 of one of the last 3 kept frames of the zone (parked vehicle, traffic jam);
* negatives: ~20 % of the total (`--neg-fraction`), drawn round-robin from the clean segments of **every** scanned
  video (good roads such as LT-183 included), deduplicated per video;
* `work/frames/<stem>.jpg` (JPEG q95, 720x576) + `frames.csv` (video, source path, time, frame index, lat, lon,
  speed, zone score) + `extract_summary.json`.

**Split-safe names**: `<video_id>__z003__t00123500` (zone 3, t = 123.500 s) and `<video_id>__n001__t...` (clean
segment 1). Everything before the second `__` is the leakage group (video + zone).

## 3. prelabel

```bash
./run.sh prelabel           # same models + rules as scan (all options of scan's model group)
```
`work/prelabel/`: `yolo/<stem>.txt` (kept boxes, class 0), `labelstudio_tasks.json` (one task per frame:
`data.image = /data/local-files/?d=frames/<stem>.jpg`, metadata `stem, video, t, kind, zone, lat, lon, info`, and
`predictions` with `model_version`, RectangleLabels `pothole` in percent coordinates, `score` = P, meta text
`det_conf / P`), `boxes.csv`, `prelabel_summary.json`.

## 4. Label Studio (review)

```bash
./labelstudio/labelstudio.sh up      # heartexlabs/label-studio:1.23.2, --cpus 2 -m 2g, http://localhost:8085
./labelstudio/labelstudio.sh down    # stop + remove the container; data stays in work/labelstudio/data
```
The container serves `work/frames` read-only at `/label-studio/files/frames`
(`LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true`, `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/label-studio/files`),
binds 127.0.0.1 only, runs as your uid and keeps its database under `work/labelstudio/data`.

Step by step:
1. `./labelstudio/labelstudio.sh up`, open http://localhost:8085, **Sign up** (the first account = admin; it is
   local only). Optional: `LS_USER=me@x.cm LS_PASSWORD=... ./labelstudio/labelstudio.sh up` creates it at first start.
2. **Create Project** - name "VIASafe potholes - Cameroon" -> *Labeling Setup* -> *Custom template* -> *Code*: paste
   `labelstudio/label_config.xml` (RectangleLabels `pothole`, Choices `road_condition` good / degraded / unpaved,
   header with video / time / GPS / prelabel P) -> Save.
3. *Settings -> Cloud Storage -> Add Source Storage* -> **Local files**: title `frames`, absolute local path
   **`/label-studio/files/frames`**, file filter `.*\.jpg`, enable *Treat every bucket object as a source file*
   -> *Check connection* -> **Add**. **Do not Sync** (the tasks come from the import; syncing would create a second
   task per image without predictions). The storage is only needed so Label Studio is allowed to serve the files.
4. *Import* -> upload `work/prelabel/labelstudio_tasks.json`. Every task shows the pre-annotations
   (Settings -> Machine learning / Annotation: keep "Show predictions to annotators" on).
5. *Label All Tasks*: for each frame - fix / delete / add `pothole` boxes (tight box around the hole itself,
   also the large close ones at the bottom of the frame and partially visible ones; no box on patches, shadows,
   manholes, puddles without a hole), choose `road_condition`, **Submit** (even with no box: a reviewed empty frame
   is a hard negative). Skip frames that are unusable (blur, wiper, night glare) - skipped tasks are not exported.
6. *Export* -> **JSON** (recommended: keeps road_condition and the stems) or **YOLO** -> save the file, e.g.
   `work/ls_export.json` / `work/ls_export_yolo.zip`.

Optional automation of steps 2-4 (needs a token from *Account & Settings*):
`./run.sh labelstudio setup --token <token>` (creates the project with the config, adds the local storage without
syncing, imports the tasks once).

## 5. export

```bash
./run.sh export work/ls_export.json                 # or the YOLO zip / extracted folder
#   --out work/export/cameroon  --by zone|video  --split 0.7,0.15,0.15  --seed 42
./run.sh export --from-prelabel                    # DEBUG ONLY: unreviewed predictions as labels
```
Output `work/export/cameroon/`: `{train,val,test}/{images,labels}`, `data.yaml`, `manifest.csv` (split, group,
boxes, road_condition, video, time, GPS, annotator), `export_summary.json`. Only annotated tasks are exported
(latest non-cancelled annotation); empty label file = reviewed background. The split is **group-aware**: every
frame of a video+zone (or of a whole video with `--by video`) goes to one split, greedy fill by size, stratified
by groups with / without potholes. The layout is both a plain ultralytics dataset and a `yolo_dirs` source of
`model-training/pothole` (which re-splits with `group_regex`, see below).

### Platform data (`--from-platform` / `platform`)
```bash
./run.sh platform http://localhost:8080 --token <user session token>   # or --api-key <X-API-Key>
./run.sh export work/ls_export.json --from-platform http://localhost:8080 --token ...
```
Pulls `GET /detections/labels/dataset?detection_type=pothole` (validated / corrected labels) and
`GET /detections/rejected/export?format=json&type=pothole` (rejected detections) and downloads their **crops** into
`work/platform/crops/{pothole,not_pothole}/` + `platform_manifest.csv`. These feed the **crop classifier** only:
this legacy command reads the old label endpoints. For detector data use `platform-pull` below: the platform now
stores a clean full frame for every detection and keeps a live, organised training dataset (api docs/TRAINING-DATA.md).

### Platform box review (`platform-pull` / `platform-push`)
```bash
./run.sh platform-pull --api http://localhost:8080 [--token <session token>] --type pothole [--since ISO] \
                       [--review-status needs_box_review] [--decided-by human] [--no-crops]
./run.sh labelstudio up && ./run.sh labelstudio setup --source platform --type pothole --token <LS token>
#   review in Label Studio (fix / add every box of the frame, Submit), Export -> JSON work/ls_platform_pothole.json
./run.sh platform-push work/ls_platform_pothole.json --api http://localhost:8080 --type pothole   # -> box_reviewed
./run.sh export work/ls_export.json work/ls_platform_pothole.json      # kit + platform frames, one group split
```
`platform-pull` reads `GET /datasets/export?type=T&format=manifest` and writes `work/platform/<T>/`: `images/` (clean
frames), `labels/` (the platform's YOLO labels), `crops/<class>/` (classifier crops: `pothole` / `not_pothole` ...),
`classes.txt`, `manifest.json`, `frames.csv` (kit frame rows, `path` relative to work), `samples.csv`,
`labelstudio_tasks.json` (platform boxes as predictions) and `label_config.xml` (the type's classes). Re-running
merges (only changed frames are downloaded again). Frame names (`<video>-<job8>__z<minute>__t<ms>`) are kit stems:
the split groups are video + job + minute. Label Studio mounts `work/platform` read-only at
`/label-studio/files/platform`; `setup --source platform` creates the project "VIASafe <type> - platform review",
the local storage (not synced) and imports only the tasks not yet in the project. `export --type traffic_sign`
(or speed_bump ...) builds a multi-class dataset from the platform frames with `work/platform/<type>/classes.txt`.

## 6. Fine-tune recipe (model-training/pothole)

`model-training/pothole/overlays/finetune_cameroon.yaml` (an overlay: `extends: ../config.yaml`):
* sources: `kaggle_sa` + `hrp4k` (inherited, cached) + **`cameroon`** = `type: local`, `path:
  /work/data/cameroon_src`, `format: yolo_dirs`, `group_regex: '^(.+?__[zn]\d+)__t\d+'` (zone-level leakage groups),
  **`oversample: 3`** (x3 Cameroon train images, after dedup + split);
* detector: **start from the old detector** (`base: model_pothole_old.pt` in `<WORK_DIR>/weights/`; the v1 detector
  `models/pothole_det_v1.pt` is the alternative), **imgsz 640**, **25 epochs**, patience 8, SGD lr0 0.002 (lrf 0.1,
  cosine, 1 warm-up epoch), **scale 0.9** (zoom up to x1.9 -> large close potholes), **multi_scale 0.25**,
  translate 0.15, mosaic with `close_mosaic: 5`;
* own outputs (`data/yolo_ft_cm`, `runs_ft_cm`, `models_ft_cm`, `state/pipeline_state_ft_cm.json`) next to v1.

Server commands (nothing is started by this kit):
```bash
# from this machine
rsync -a --exclude work --exclude .env model-training/pothole/ user@server:~/viasafe-pothole/
rsync -a --delete model-training/pothole-dataset/work/export/cameroon/ user@server:~/viasafe-pothole/work/data/cameroon_src/
rsync -a api/models/backup-before-v1/model_pothole.pt user@server:~/viasafe-pothole/work/weights/model_pothole_old.pt
# on the server
cd ~/viasafe-pothole
./run.sh build && ./run.sh test
C=/project/overlays/finetune_cameroon.yaml
./run.sh download --config $C          # copies cameroon_src into data/raw/cameroon (public sources cached)
./run.sh verify_convert --config $C    # check data/yolo_ft_cm/report.md: cameroon counts + oversampled copies
./run.sh train_detector --config $C    # ./run.sh logs ; ./run.sh status --config $C
# optional full chain -> calibrated cards + install bundle in models_ft_cm/install/
./run.sh all --config $C
```
Note: reviewed frames without boxes are *background* images for `verify_convert`, which keeps backgrounds at
`convert.negative_fraction` (0.20 in the overlay) of each split over **all** sources and moves the rest to
`spare_negatives` (classifier crops only). Raise `convert.negative_fraction` if the Cameroon hard negatives
(zone frames where the old detector fired on patches / shadows) should all reach the detector.
New labels later: re-export, rsync again, `rm -rf work/data/raw/cameroon` on the server (the local copy is
cached by its `.extracted` marker), then `./run.sh reset verify_convert --config $C --purge` and rerun.
Compare on the videos before installing: `./run.sh scan VIDEO --det runs_ft_cm/.../best.pt` here (different
`--work` dir to keep both reports).

## Results on the sample videos (2026-10-19, defaults)

| video | status | analysed frames | kept boxes | GPS fixes | zones | zone time | scan time |
|---|---|---|---|---|---|---|---|
| `api/LTTR 458 AV_24_04 (2).mp4` (22:00, 720x576) | scanned | 1317 | 194 in 167 frames | 476 | **13** | 5:08 | 8.5 min |
| `~/Downloads/LT-183-GO_3.mp4` (47:12, 720x288 -> 576) | scanned | 2824 | 91 in 87 frames | 1370 | **5** (2-29 s each) | 0:51 | 17 min |
| `~/Downloads/lv_0_*.mp4` (5 videos, 1080x1920 / 862x1920) | skipped: portrait | - | - | - | - | - | <1 s |
| `~/Downloads/fullscreen intro.mp4` (1920x1080 ad clip) | skipped: no OSD | - | - | - | - | - | 5 s |

LTTR zones (start-end): 0:03-1:33, 1:49-2:17, 3:02-3:18, 3:46-3:58, 4:16-5:17, 5:41-5:55, 6:43-6:46, 7:57-8:07,
9:04-9:24, 10:09-10:52, 19:16-19:18, 20:11-20:16, 21:01-21:04 (GPS track on the N5 through Bandja).
`extract`: 303 frames (242 zone frames: LTTR 199 / LT-183 43; 61 negatives: LTTR 31 / LT-183 30; 7 near-duplicates
dropped) in 9 s. `prelabel`: 119 boxes on 95 frames (94 of 242 zone frames, 1 of 61 negatives) in 1.6 min.
The thumbnails confirm the motivation: the large, close potholes in the LTTR zones are mostly *not* boxed (only
small distant ones are), and several LT-183 boxes are false positives (tree crowns at the horizon, laterite
shoulder) - both are exactly what the Label Studio review fixes.

## Tests

```bash
./run.sh test        # ~/.cache/viasafe-testvenv/bin/python -m pytest -q tests  (pytest + numpy only)
```
Covered: OSD parsing (separators, dropped dots, garbage, bounding box), GPS track outliers / interpolation, road /
size / classifier rules, crop box, zone windows / merging / thresholds / clean segments / thumbnails, dHash
dedup, YOLO <-> Label Studio conversions, stems / groups, group split, LS JSON and YOLO-zip export, platform rows.
The pothole project changes (`extends`, `group_regex`, `oversample`, extra train args) are tested in
`model-training/pothole/tests/test_finetune_overlay.py` (run in its image: `./run.sh test`).
