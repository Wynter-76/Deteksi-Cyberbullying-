FROM python:3.10-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY --chown=user:user . .
RUN python src/train_baseline.py

USER user
EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--chdir", "app", "app:app"]
