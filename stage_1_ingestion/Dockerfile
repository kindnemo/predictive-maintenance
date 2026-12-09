FROM python:3.12-slim
WORKDIR /app
COPY stage_1_ingestion/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY stage_1_ingestion/ingestion ./ingestion
CMD ["python", "ingestion/ingestion_worker.py"]
