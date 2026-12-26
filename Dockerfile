FROM python:3.12-slim AS base
WORKDIR /app
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir -r requirements-api.txt
COPY features.py .

FROM base AS training
COPY train.py .
COPY data/concrete_data.csv data/
RUN python train.py

FROM base AS service
COPY predict.py .
COPY --from=training --chown=65534:65534 /app/models/model.joblib models/
USER 65534:65534
EXPOSE 9696
CMD ["python", "-m", "uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]
