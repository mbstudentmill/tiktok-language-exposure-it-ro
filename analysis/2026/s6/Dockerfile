# S6 hand-label sampler (T-48). Build context = analysis/2026 (reuses language_detection.py: method B).
FROM python:3.11-slim
WORKDIR /app/s6
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir "pandas==2.2.3" "lingua-language-detector==2.0.2"
COPY language_detection.py /app/
COPY s6/s6_sample.py s6/s6_progress.py ./
CMD ["python", "s6_sample.py"]
