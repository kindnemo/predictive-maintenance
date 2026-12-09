FROM python:3.12-slim
WORKDIR /app
COPY stage_3_dashboard/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY stage_3_dashboard ./stage_3_dashboard
COPY stage_2_ai_engine/shared ./stage_2_ai_engine/shared
ENV PYTHONPATH=/app/stage_3_dashboard:/app/stage_2_ai_engine
WORKDIR /app/stage_3_dashboard
CMD ["python", "api_server.py"]
