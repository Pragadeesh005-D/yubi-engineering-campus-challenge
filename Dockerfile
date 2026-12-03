FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    YUBI_DB_PATH=/tmp/yubi_voice_safety/audit.db

WORKDIR /app

RUN pip install --no-cache-dir \
    streamlit==1.68.0 \
    altair==6.3.0 \
    pandas==2.3.2 \
    faster-whisper==1.2.1 \
    av==18.1.1

COPY src/ /app/src/
COPY tests/ /app/tests/
COPY README.md SUBMISSION.md /app/

EXPOSE 8501

CMD ["streamlit", "run", "src/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
