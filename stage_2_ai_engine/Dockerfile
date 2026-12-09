FROM python:3.12-slim
WORKDIR /app
COPY stage_2_ai_engine/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --timeout 300 --retries 10 torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --timeout 300 --retries 10 -r requirements.txt
COPY stage_2_ai_engine ./stage_2_ai_engine
COPY stage_1_ingestion/ingestion ./stage_1_ingestion/ingestion
ENV PYTHONPATH=/app/stage_2_ai_engine
CMD ["python", "stage_2_ai_engine/analytical_engine.py"]
