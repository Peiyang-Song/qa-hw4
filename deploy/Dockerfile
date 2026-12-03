# Hugging Face Space (Docker SDK) serving the final system: GET /answer?question=... and a web UI at /.
# Secrets (Space settings -> Variables and secrets): LITELLM_API_KEY, LITELLM_BASE_URL. LLM_BUDGET_USD stops new
# gateway calls once the key's reported spend reaches it (the key's own cap is $90).
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2 \
    LLM_TIMEOUT_SECONDS=15 \
    LLM_MAX_RETRIES=1 \
    LLM_BUDGET_USD=85
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
# Bake the local models into the image so a cold start does not download them.
RUN python -c "from huggingface_hub import snapshot_download as d; [d(m, ignore_patterns=['*.bin', '*.h5', '*.msgpack', '*.onnx', 'onnx/*', 'openvino/*']) for m in ('intfloat/e5-small-v2', 'cross-encoder/ms-marco-MiniLM-L-6-v2', 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli')]"

EXPOSE 7860
CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "7860"]
