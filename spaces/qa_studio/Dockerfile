FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HF_DATASET_REPO=tensorfiend/code2music-omni \
    TUNEVLM_VIEWER_READ_ONLY=1 \
    TUNEVLM_VIEWER_ALLOW_RENDER=1 \
    TUNEVLM_VIEWER_CACHE_DIR=/tmp/qa_studio_cache \
    TUNEVLM_REPO_ROOT=/app \
    PYTHONPATH=/app/src

# Install minimal system audio libs + Node 22 for pure-Node Superdough Strudel rendering
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      curl ca-certificates gnupg ffmpeg libsndfile1 libpulse0 libjack-jackd2-0 && \
    (apt-get install -y -qq --no-install-recommends libpipewire-0.3-0t64 libasound2t64 || \
     apt-get install -y -qq --no-install-recommends libpipewire-0.3-0 libasound2) && \
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash - >/dev/null && \
    apt-get install -y -qq --no-install-recommends nodejs && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Strudel pure-Node verifier & Superdough renderer dependencies
COPY package.json package-lock.json ./
COPY verifier/patch-kabelsalat.mjs ./verifier/patch-kabelsalat.mjs
RUN npm ci --omit=dev && \
    node -e 'import("node-web-audio-api").then(m => { new m.OfflineAudioContext(2, 44100, 44100); console.log("node-web-audio-api OK"); })'

# Install lightweight Python runtime dependencies (no torch/CUDA bloat)
RUN pip install --no-cache-dir \
      "fastapi>=0.115.0" \
      "uvicorn[standard]>=0.32.0" \
      "huggingface_hub>=0.28.0" \
      "requests>=2.32.0" \
      "pandas>=2.2.0" \
      "pyarrow>=18.0.0" \
      "pydantic>=2.9.0" \
      "pyyaml>=6.0.2" \
      "numpy>=1.26.0"

# Copy application code, verifier, configs, and bundled sound catalog
COPY verifier ./verifier
COPY assets ./assets
COPY configs ./configs
COPY src ./src
COPY app.py ./app.py

# HF Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user && \
    mkdir -p /tmp/qa_studio_data /tmp/qa_studio_cache && \
    chown -R user:user /app /tmp/qa_studio_data /tmp/qa_studio_cache

USER user
EXPOSE 7860

CMD ["python", "app.py"]
