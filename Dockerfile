FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_ENABLE_TELEMETRY=false \
    MLFLOW_TRACKING_URI=sqlite:////app/state/tracking.db GIT_PYTHON_REFRESH=quiet \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HOME=/app
WORKDIR /app
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt && \
    useradd -u 10001 -M researcher && mkdir -p /app/state /app/data && chown -R researcher /app
COPY risk risk
COPY service service
COPY checks checks
COPY migrations migrations
COPY alembic.ini .
USER researcher
CMD ["sh","-ec","python -m alembic upgrade head && exec uvicorn service.api:app --host 0.0.0.0 --port 8000 --no-access-log"]
