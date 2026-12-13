FROM python:3.12-slim
WORKDIR /app
COPY Dockerfiles/dashboard/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY dashboard/ dashboard/
COPY api/ api/
COPY pipeline/ pipeline/
CMD ["uvicorn", "dashboard.main:app", "--host", "0.0.0.0", "--port", "8001"]
