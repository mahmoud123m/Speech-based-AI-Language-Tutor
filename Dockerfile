# ===============================
# Base image with CUDA (GPU)
# ===============================
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

# ===============================
# Environment setup
# ===============================
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# ===============================
# System dependencies
# ===============================
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# ===============================
# Python dependencies
# ===============================
COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

# ===============================
# Copy application code
# ===============================
COPY . .

# ===============================
# Expose Streamlit port
# ===============================
EXPOSE 8501

# ===============================
# Run Streamlit
# ===============================
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
