FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Single resolution pass with the CPU wheel index first: torch/torchvision are
# pinned in requirements.txt, so nothing here can silently re-resolve them to
# a CUDA-bundled build from the default PyPI index.
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    -r requirements.txt

COPY app ./app
COPY weights ./weights
COPY sample_data ./sample_data

ENV WEIGHTS_DIR=/app/weights \
    SAMPLE_DATA_DIR=/app/sample_data \
    TMP_DIR=/tmp/mri_toolkit \
    MRI_TOOLKIT_DEVICE=cpu \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
