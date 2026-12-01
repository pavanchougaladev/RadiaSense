FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

# Runtime libraries used by Pillow/scikit-image. curl is intentionally avoided
# so the image stays small; health checks use Python's standard library.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# CPU-only Torch keeps the image practical for the default deployment. Pass
# --build-arg INSTALL_TORCH=none to use the standard PyPI wheels instead.
ARG INSTALL_TORCH=cpu
RUN pip install --upgrade pip \
    && if [ "$INSTALL_TORCH" = "cpu" ]; then \
         pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision; \
       fi \
    && pip install -r requirements.txt

COPY . .

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser
USER appuser

EXPOSE 8000 8501

# Default command runs the API. docker-compose.yml overrides this for the UI.
CMD ["uvicorn", "radiasense.api:app", "--host", "0.0.0.0", "--port", "8000"]
