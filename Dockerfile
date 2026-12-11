FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV FASTEMBED_CACHE=/app/models \
    HOST=0.0.0.0 PORT=7860 FORWARDED_ALLOW_IPS=* HTTPS_ONLY=1 PYTHONUNBUFFERED=1
# bake the embedding model into the image for faster cold starts
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/models')"

COPY app.py search.py cases.py ./
COPY static ./static
RUN chown -R user:user /app
USER user
EXPOSE 7860
CMD ["python", "app.py"]
