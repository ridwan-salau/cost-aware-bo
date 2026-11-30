# Clean-room offline-capable container template for on-premises / enclave HPO.
# Build (online, to install dependencies and cache public weights/data):
#   docker build -t eeipu-enclave-bench -f benchmarks/on_prem_enclave/Dockerfile .
# Run strictly offline (--network=none) with local volume mounts:
#   docker run --rm --network=none \
#     -v "$(pwd)/data:/workspace/data:ro" \
#     -v "$(pwd)/results:/workspace/results" \
#     eeipu-enclave-bench --budget-sec 120 --n-init 6 --seeds 0 1 2

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WANDB_MODE=disabled

WORKDIR /workspace

# Install CPU PyTorch, torchvision, and eeipu from local source
COPY pyproject.toml LICENSE AUTHORS.md README.md /workspace/
COPY cost_aware_bo /workspace/cost_aware_bo
COPY eeipu /workspace/eeipu
COPY benchmarks/on_prem_enclave /workspace/benchmarks/on_prem_enclave

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir .

# Run as non-root user for least-privilege execution inside local or TEE hosts
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /workspace
USER appuser

WORKDIR /workspace/benchmarks/on_prem_enclave

ENTRYPOINT ["python", "run_benchmark.py"]
CMD ["--budget-sec", "120", "--n-init", "6", "--seeds", "0", "1", "2", "--data-dir", "/workspace/data", "--output-dir", "/workspace/results"]
