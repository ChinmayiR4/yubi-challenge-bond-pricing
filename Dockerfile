# Pinned base image: same Python patch release the test suite was developed and run on.
FROM python:3.13.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first so the layer is cached across source edits.
COPY requirements.lock .
RUN pip install --no-cache-dir --no-deps -r requirements.lock

COPY pyproject.toml run.sh ./
COPY src ./src
COPY tests ./tests
COPY bench ./bench
COPY data ./data

CMD ["sh", "run.sh"]
