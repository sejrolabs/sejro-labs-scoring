FROM python:3.11-slim-bookworm AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

FROM base AS tooling

RUN python -m pip install poetry==2.5.1 \
    && python -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"
WORKDIR /app
COPY pyproject.toml poetry.lock ./

FROM tooling AS test

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN poetry install --no-root --no-interaction
COPY src ./src
COPY tests ./tests
ENV PYTHONPATH=/app/src
RUN pytest -q

FROM tooling AS serving-dependencies

RUN poetry install --only serving --no-root --no-interaction \
    && python -m pip check

FROM base AS runtime

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    PORT=8080
WORKDIR /app
COPY --from=serving-dependencies /opt/venv /opt/venv
COPY src ./src
RUN groupadd --gid 10001 scoring \
    && useradd --uid 10001 --gid scoring --no-create-home scoring
USER 10001:10001
EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s \
    CMD ["python", "-c", "from os import environ; from urllib.request import urlopen; urlopen('http://127.0.0.1:' + environ['PORT'] + '/health', timeout=2).close()"]
CMD ["sh", "-c", "exec uvicorn mktscore.api.app:app --host 0.0.0.0 --port \"$PORT\""]
