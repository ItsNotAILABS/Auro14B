FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
WORKDIR /app
RUN pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cpu && pip install 'numpy>=1.26,<3'
COPY auro_foundry/ auro_foundry/
COPY hosted_chat.py hosted_chat.py
COPY hosted/ hosted/
RUN useradd -m -u 1000 auro
USER auro
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=4s --start-period=180s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','7860')+'/healthz',timeout=3)"
CMD ["sh", "-c", "exec python hosted_chat.py --host 0.0.0.0 --port ${PORT:-7860} --checkpoint /weights/final.pt --sha256 \"${AURO_CHECKPOINT_SHA256:?required}\" --threads ${AURO_THREADS:-2}"]
