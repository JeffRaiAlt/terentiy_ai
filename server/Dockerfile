FROM python:3.13-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libGL/libglib/libgomp are required by the OpenCV/PyTorch worker targets.
# They are harmless for API-only containers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md alembic.ini ./
COPY src ./src
COPY migrations ./migrations
COPY config ./config
RUN python -m pip install .

FROM base AS api
CMD ["terentiy-server", "--config", "/app/config/server.toml"]

FROM base AS worker
# The default deployment is CPU-only.  Install PyTorch from its CPU wheel index
# before resolving the ML extra, so a host without a GPU does not receive CUDA
# runtime packages.  The GPU-specific target below is opt-in.
RUN python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        "torch==2.6.0" "torchvision==0.21.0" \
    && python -m pip install ".[ml]"
RUN mkdir -p /tmp/ultralytics/Ultralytics \
    && chmod 777 /tmp/ultralytics /tmp/ultralytics/Ultralytics
ENV YOLO_CONFIG_DIR=/tmp/ultralytics
CMD ["terentiy-server-worker", "--config", "/app/config/server.toml"]

FROM base AS worker-gpu
# This target is selected only through compose.gpu.yaml on a host configured
# with the NVIDIA Container Toolkit.
RUN python -m pip install ".[ml]"
RUN mkdir -p /tmp/ultralytics/Ultralytics \
    && chmod 777 /tmp/ultralytics /tmp/ultralytics/Ultralytics
ENV YOLO_CONFIG_DIR=/tmp/ultralytics
CMD ["terentiy-server-worker", "--config", "/app/config/server.toml"]
