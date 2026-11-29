# Build only on a connected machine. Models are mounted, never baked into layers.
FROM python:3.13-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
    libsm6 libxext6 && rm -rf /var/lib/apt/lists/*
COPY requirements*.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
COPY app ./app
COPY tools ./tools
COPY config ./config
COPY .env.example ./
EXPOSE 18002
CMD ["python", "-m", "tools.run"]
