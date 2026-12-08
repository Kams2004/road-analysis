"""Read-only export of the traffic-sign training data of one instance (database rows + objects of the `datasets`
bucket) for the sign training kit. Writes /tmp/own_export/{frames,crops}/ + frames.jsonl + crops.jsonl.
Nothing is written to the database or to the bucket."""
import asyncio, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from minio import Minio
from sqlalchemy import text
from app.core.config import settings
from app.core.db.session import AsyncSessionLocal

TAG = sys.argv[1]                      # prod | test
WITH_FRAMES = "frames" in sys.argv[2:]
OUT = "/tmp/own_export"
BUCKET = settings.MINIO_BUCKET_DATASETS

def client():
    return Minio(settings.MINIO_ENDPOINT, access_key=settings.MINIO_ACCESS_KEY, secret_key=settings.MINIO_SECRET_KEY,
                 secure=bool(getattr(settings, "MINIO_SECURE", False)))

def fetch(job):
    key, dst = job
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    try:
        client().fget_object(BUCKET, key, dst)
        return True
    except Exception as exc:
        return f"{key}: {type(exc).__name__}"

async def main():
    os.makedirs(f"{OUT}/frames", exist_ok=True); os.makedirs(f"{OUT}/crops", exist_ok=True)
    async with AsyncSessionLocal() as db:
        frames = (await db.execute(text("""select frame_key, group_key, image_key, image_width, image_height, labels::text,
            box_reviewer, box_reviewed_at::text from training_frames
            where detection_type='traffic_sign' and review_status='box_reviewed' and status in ('active','empty')"""))).all() if WITH_FRAMES else []
        crops = (await db.execute(text("""select id, frame_key, group_key, source_name, decision, decided_by, reason_code,
            rejection_kind, classifier_class, class_name, bbox_x1, bbox_y1, bbox_x2, bbox_y2, frame_number, confidence, crop_key
            from training_samples where detection_type='traffic_sign' and state='active' and not excluded and crop_key is not null"""))).all()
    jobs = []
    with open(f"{OUT}/frames.jsonl", "w") as f:
        for r in frames:
            name = f"{TAG}_{r.frame_key}.jpg"
            jobs.append((r.image_key, f"{OUT}/frames/{name}"))
            f.write(json.dumps({"id": f"{TAG}_{r.frame_key}", "file": name, "group": r.group_key, "w": r.image_width,
                                "h": r.image_height, "labels": json.loads(r.labels or "[]"), "instance": TAG}) + "\n")
    with open(f"{OUT}/crops.jsonl", "w") as f:
        for r in crops:
            name = f"{TAG}_{r.id}.jpg"
            jobs.append((r.crop_key, f"{OUT}/crops/{name}"))
            f.write(json.dumps({"id": f"{TAG}_{r.id}", "file": name, "group": r.group_key, "video": r.source_name,
                                "decision": r.decision, "decided_by": r.decided_by, "reason": r.reason_code,
                                "kind": r.rejection_kind, "cls": r.classifier_class, "det_cls": r.class_name,
                                "box": [r.bbox_x1, r.bbox_y1, r.bbox_x2, r.bbox_y2], "frame_number": r.frame_number,
                                "conf": r.confidence, "instance": TAG}) + "\n")
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(fetch, jobs))
    bad = [r for r in res if r is not True]
    print(TAG, "frames", len(frames), "crops", len(crops), "objects fetched", len(res) - len(bad), "failed", len(bad), bad[:3])

asyncio.run(main())
