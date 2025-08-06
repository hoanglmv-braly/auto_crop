# Base image Python 3.10 slim
FROM python:3.10-slim

# Cài đặt hệ thống cần thiết cho OpenCV
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      libglib2.0-0 \         
      libsm6 \                 
      libxext6 \              
      libxrender1 \           
      libgl1 \                
      gcc && \
    rm -rf /var/lib/apt/lists/*

# Cài pip dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code vào container
COPY ./app /app
WORKDIR /app

# Chạy app với Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
