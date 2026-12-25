# CPU-only image serving the Streamlit demo on port 8501.
#   docker build -t nlp-project .
#   docker run -p 8501:8501 nlp-project
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# CPU wheels of PyTorch avoid pulling CUDA libraries into the image.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
 && pip install -r requirements.txt

# Unprivileged runtime user; copying with --chown avoids a second copy of
# every file that a later `chown -R` layer would create.
RUN useradd --create-home --uid 1000 appuser && chown appuser:appuser /app
COPY --chown=appuser:appuser . .
USER appuser

# Bake data, weights and the dense index into the image so that the container
# starts without network access. Fine-tuned models come from the build context
# or, failing that, from the checksum-verified GitHub release; if both are
# unavailable the pipeline falls back to the pretrained zero-shot models, which
# download_models.py then caches.
RUN python data/scripts/download_scifact.py \
 && python -m src.preprocessing --config configs/config.yaml \
 && python data/scripts/weights.py download \
 && python data/scripts/download_models.py --config configs/config.yaml \
 && (test -f artifacts/models/tfidf_verifier.joblib || python train.py --config configs/baseline.yaml) \
 && python -m src.inference --config configs/config.yaml --build-index

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
