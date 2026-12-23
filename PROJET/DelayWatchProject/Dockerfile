# Image unique de DelayWatch : API (commande par défaut) et interface (commande de compose).
# Elle ne contient ni données, ni modèle, ni secret (cf. docs/adr/005-image-docker.md).
# Python 3.12 au minimum : scikit-learn >= 1.10 ne s'installe pas sur Python 3.11.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DELAYWATCH_PROJECT_ROOT=/app \
    DELAYWATCH_MODEL_DIR=/app/models \
    DELAYWATCH_LOG_DIR=/app/logs \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Dépendances avant le code : cette couche reste en cache tant que la liste ne change pas.
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

# Code et paramètres (params.yaml est lu par l'API ; README.md est exigé par pyproject.toml).
COPY pyproject.toml README.md params.yaml ./
COPY delaywatch/ delaywatch/
COPY ui/ ui/
RUN pip install --no-cache-dir --no-deps .

# Utilisateur sans privilèges ; models/ est un point de montage, logs/ doit être inscriptible.
RUN useradd --uid 10001 --user-group --create-home delaywatch \
    && mkdir -p /app/models /app/logs \
    && chown delaywatch:delaywatch /app/logs
USER delaywatch

EXPOSE 8000 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "delaywatch.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
