# The tracking service.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 JOBS_DIR=/jobs
COPY requirements.txt .
# The cache keeps finished downloads between builds; it is not part of the image.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 60 --retries 10 -r requirements.txt
# The detector is downloaded while building, so running needs no internet.
COPY scripts/fetch_model.py scripts/
RUN python scripts/fetch_model.py
COPY tracker tracker
COPY service service
RUN useradd --create-home app && mkdir /jobs && chown app /jobs
USER app
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
