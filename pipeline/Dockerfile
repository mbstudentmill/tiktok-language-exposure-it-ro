# TikTok Research API extraction - 2026 run
# (2026 CHANGE: removed the unused generated config.py and gcc; added validate_extraction.py)
FROM python:3.11-slim

WORKDIR /app

# Prevents Python from writing pyc files and buffering output
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY config_vault.py fetch_videos.py validate_extraction.py api_probe.py delete_unavailable.py daily_pull.py snapshot_pull.py backtrack_pull.py validate_runs.py count_eligibility.py ./

CMD ["python", "fetch_videos.py"]
