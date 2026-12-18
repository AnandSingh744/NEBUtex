# One image for both front doors: the web app (default) and the REST API.
#   docker build -t nebutex .
#   docker run --env-file .env -p 8501:8501 nebutex
#   docker run --env-file .env -p 8000:8000 nebutex uvicorn api.main:app --host 0.0.0.0
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MODEL_CACHE_DIR=/app/models DATA_DIR=/data

# Libraries first: Docker reuses this slow layer until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding and reranking models into the image, so containers start without the internet.
COPY research_agent/ research_agent/
RUN python -c "from research_agent.embedder import embed_query; from research_agent.reranker import _get_model; embed_query('x'); _get_model()"

COPY . .

# Run as an ordinary user: a break-in then can't change the app or the system.
RUN useradd --create-home app && mkdir -p /data && chown app /data
USER app
VOLUME /data

EXPOSE 8501 8000
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
