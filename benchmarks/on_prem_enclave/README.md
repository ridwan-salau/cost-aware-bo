# On-Premises / Enclave Clean-Room Benchmarks

This directory evaluates `eeipu` (`EEIPUOptimizer`) on two 2-stage vision pipelines using **public CIFAR-10 data only**, running offline on local hardware (Mac CPU/MPS or Linux CPU/GPU) or inside a `--network=none` container:

- **Benchmark A (ResNet-18):** Stage 0 resizes images (`0__img_size`) and extracts frozen ResNet-18 embeddings for `0__train_samples` images; Stage 1 trains a 2-layer MLP classifier.
- **Benchmark B (ViT-B/16):** Stage 0 center-crops (`0__crop_pct`) and extracts frozen Vision Transformer (`vit_b_16`) embeddings for `0__train_samples` images; Stage 1 trains a 2-layer MLP classifier.
- **Baselines & Ablation:** `RAND`, `EI` (`LogExpectedImprovement`), `EI_CACHE` (passive Stage 0 disk cache ablation), and `EEIPU`.
- **Tamper-evident provenance audit log:** Append-only SHA-256 hash-chained JSONL recording `eeipu_version`, `backbone_id`, `dataset_manifest_hash`, `model_weights_hash`, hyperparameters, cache status, stage costs, and validation accuracy, verified after every trial with `verify_audit_log` and `verify_tamper_detection`.

## Reproduce Locally

```bash
pip install -e ../..
pip install torchvision
python run_benchmark.py --backbone resnet18 --budget-sec 120 --n-init 6 --seeds 0 1 2
python plot_results.py --results-dir ./results --budget-sec 120

python run_benchmark.py --backbone vit_b_16 --val-samples 300 --budget-sec 120 --n-init 4 --seeds 0 1 2 --output-dir ./results_vit
python plot_results.py --results-dir ./results_vit --budget-sec 120 --fig-label fig:benchmark_vit \
  --caption "Mean validation accuracy and cumulative candidate throughput across seeds versus elapsed compute budget on public CIFAR-10 with a frozen ViT-B/16 backbone (Apple M1)."

pdflatex technical_note.tex && pdflatex technical_note.tex
```

## Offline Container Run (`--network=none`)

```bash
docker build -t eeipu-enclave-bench -f Dockerfile ../..
docker run --rm --network=none \
  -v "$(pwd)/data:/workspace/data:ro" \
  -v "$(pwd)/results_docker:/workspace/results" \
  eeipu-enclave-bench --budget-sec 120 --n-init 6 --seeds 0 1 2
```
