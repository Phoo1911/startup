FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000 HF_HOME=/app/model-cache \
    EMBEDDING_MODEL=BAAI/bge-m3 AH_EMBEDDING_MODEL=BAAI/bge-m3 AH_VECTORSTORE_DIR=cache \
    AH_LLM_PROVIDER=google AH_LLM_MODEL=gemini-2.5-pro
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home appuser && mkdir -p /app/cache /app/model-cache && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/api/ready',timeout=4)"
CMD ["sh", "-c", "exec python -m uvicorn web.fastapi_app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
