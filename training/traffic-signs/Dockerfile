# VIASafe traffic-sign training - CPU only (AVX2 server, no GPU)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/work/.ultralytics \
    MPLCONFIGDIR=/work/.home/matplotlib \
    HOME=/work/.home \
    OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 \
    SIGNS_WORK_DIR=/work

# libgl/glib only needed if a dependency drags in full opencv-python; util-linux provides ionice
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 util-linux procps \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1

WORKDIR /app
COPY requirements.txt .
# ultralytics depends on opencv-python (GUI build); replace it by the headless build
RUN pip install -r requirements.txt \
    && (pip uninstall -y opencv-python || true) \
    && pip install --force-reinstall --no-deps opencv-python-headless==5.0.0.93 \
    && python -c "import torch, ultralytics, cv2; print('torch', torch.__version__, 'ultralytics', ultralytics.__version__, 'cv2', cv2.__version__)"

COPY entrypoint.sh /entrypoint.sh
COPY config.yaml taxonomy.yaml /app/
COPY signs /app/signs
COPY templates /app/templates
COPY tests /app/tests
RUN chmod 755 /entrypoint.sh && chmod -R a+rX /app

ENTRYPOINT ["/entrypoint.sh"]
CMD ["status"]
