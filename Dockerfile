# Interview Trainer Agent — container image
# Build:  docker build -t interview-trainer-agent .
# Run:    docker run -p 8501:8501 --env-file .env interview-trainer-agent
#
# Deploys as-is to IBM Cloud Code Engine, Streamlit Community Cloud (no
# Dockerfile needed there — it builds from requirements.txt directly), or
# any container host. Credentials are still entered per-session in the
# sidebar by default; env vars / --env-file are only a local-dev fallback
# (see watsonx_client.py).

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# SQLite session-history DB and the embeddings cache live under ./data —
# mount this as a volume in production so history survives container
# restarts/redeploys instead of resetting each time.
RUN mkdir -p /app/data
VOLUME ["/app/data"]

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
