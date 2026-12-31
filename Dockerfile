FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=8000 \
    MEDAGENT_VAR_DIR=/app/var \
    MEDAGENT_TZ_OFFSET_MINUTES=480 \
    MEDAGENT_NO_BROWSER=1

WORKDIR /app

COPY main.py ./
COPY src ./src
COPY data/labels ./data/labels
COPY data/curated ./data/curated
COPY data/sources ./data/sources

RUN addgroup --system medagent \
    && adduser --system --ingroup medagent --no-create-home medagent \
    && mkdir -p /app/var \
    && chown -R medagent:medagent /app

USER medagent
EXPOSE 8000
VOLUME ["/app/var"]

HEALTHCHECK --interval=30s --timeout=4s --start-period=8s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)"]

CMD ["python", "main.py"]
