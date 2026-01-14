FROM python:3.12-slim
# FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

WORKDIR /app

# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

RUN apt-get update && apt-get install -y python3.12 python3-pip git
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt torch --index-url https://download.pytorch.org/whl/cu124

# EXPOSE 8000

COPY . .

# Mount volume for model storage
# VOLUME /app/models
VOLUME /app/models /app/vectors

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]