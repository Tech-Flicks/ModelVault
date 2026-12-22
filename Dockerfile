FROM node:24-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app ./app
COPY --from=web /web/dist ./static
COPY docker-entrypoint.sh /usr/local/bin/

ARG VERSION=dev
ENV MODELVAULT_VERSION=$VERSION PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/data HF_HOME=/data/huggingface HF_HUB_DISABLE_TELEMETRY=1 \
    MODELS_DIR=/models DATA_DIR=/data STATIC_DIR=/app/static
# hf_xet sizes its download buffer from the server's RAM: 5 GB for one download on a 64 GB server.
# About 1 GB was as fast in tests.
ENV HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_SIZE=1gb \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_PERFILE_SIZE=256mb \
    HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT=1500mb
# A fixed threshold makes glibc return large buffers to the system as soon as they are freed.
ENV MALLOC_MMAP_THRESHOLD_=1048576
# Unraid shows this image next to the container.
LABEL net.unraid.docker.icon="https://raw.githubusercontent.com/Tech-Flicks/ModelVault/main/frontend/public/icon.png"
VOLUME ["/models", "/data"]
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/api/health', timeout=4)"]
ENTRYPOINT ["docker-entrypoint.sh"]
# One process on purpose: the download queue lives in it.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--timeout-graceful-shutdown", "3"]
