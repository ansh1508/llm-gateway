FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# The embedding model goes into the image, so starting up doesn't depend on Hugging Face.
COPY gateway/routing/embed.py gateway/routing/embed.py
RUN python -c "from gateway.routing.embed import embed; embed(['warm up'])"
COPY gateway/ gateway/
CMD ["uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8000"]
