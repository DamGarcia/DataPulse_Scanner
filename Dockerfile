# syntax=docker/dockerfile:1.4
FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir build && \
    pip wheel --no-cache-dir --wheel-dir=/build/wheels .

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_USER=datapulse

RUN groupadd --gid 10001 ${APP_USER} && \
    useradd --uid 10001 --gid ${APP_USER} --shell /bin/bash --create-home ${APP_USER}

WORKDIR /home/${APP_USER}/app

COPY --from=builder /build/wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

COPY --chown=${APP_USER}:${APP_USER} src/ ./src/

USER ${APP_USER}

ENTRYPOINT ["python", "-m", "datapulse"]
