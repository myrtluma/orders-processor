FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt requirements-mlops.txt requirements-gliner.txt ./
# CPU-only PyTorch; model training is performed separately in Colab.
RUN python -m pip install --upgrade pip \
 && python -m pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install -r requirements.txt -r requirements-mlops.txt -r requirements-gliner.txt \
 && python -m spacy download ru_core_news_lg \
 && python -m pip check
COPY app ./app
COPY scripts ./scripts
COPY migrations ./migrations
COPY checks ./checks
COPY main.py alembic.ini ./
# Runtime files are mounted by Compose, never baked into the image.
RUN mkdir -p data models models_registry results datasets configs certs
EXPOSE 8000
CMD ["python", "main.py", "--watch", "--metrics", "--lifecycle"]
