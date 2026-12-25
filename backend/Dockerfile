FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    fastapi==0.115.12 \
    pydantic==2.11.3 \
    sqlalchemy==2.0.38

COPY configs ./configs
COPY data ./data
COPY models ./models
COPY reports ./reports
COPY ml ./ml
COPY backend ./backend

EXPOSE 8000
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
