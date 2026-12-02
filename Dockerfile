FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    POETRY_NO_INTERACTION=1

WORKDIR /app

# Install Poetry and create an isolated application environment.
RUN python -m pip install poetry==2.5.2 \
 && python -m venv /opt/venv

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# Install locked production dependencies.
COPY pyproject.toml poetry.lock ./

RUN poetry install --only main --no-root \
 && python -m pip check

COPY app ./app
COPY scripts ./scripts
COPY migrations ./migrations
COPY tests ./tests
COPY main.py alembic.ini ./

# Runtime files are mounted by Compose.
RUN mkdir -p data models models_registry results datasets configs certs

EXPOSE 8000

CMD ["python", "main.py", "--watch", "--metrics", "--lifecycle"]
