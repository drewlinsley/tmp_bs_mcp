FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl git && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy server code
COPY server/ /app/server/
COPY models/ /app/models/
COPY data/condition_embeddings.pt /app/data/condition_embeddings.pt
COPY data/eeg_pretrain_dataset_safe.py /app/data/eeg_pretrain_dataset_safe.py
COPY utils/ /app/utils/

# Copy classifiers + checkpoint
COPY checkpoint/best_model.pt /app/checkpoint/best_model.pt
COPY server/classifiers/ /app/server/classifiers/
COPY server/feature_classifiers/ /app/server/feature_classifiers/

EXPOSE 8080

CMD ["python", "server/mcp_server.py", \
     "--checkpoint", "/app/checkpoint/best_model.pt", \
     "--classifier-dir", "/app/server/classifiers", \
     "--feature-classifier-dir", "/app/server/feature_classifiers", \
     "--port", "8080", "--device", "cuda"]
