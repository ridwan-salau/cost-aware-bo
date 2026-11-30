# On-Premises & Enclave Execution Guide

EEIPU is designed for environments where data cannot leave locally controlled hardware or hardware trusted execution environments (TEEs):

- **Offline by default:** Core optimization runs in-process on CPU or local GPU with no required network calls or external experiment tracking (`wandb` is optional and disabled when `WANDB_MODE=disabled`).
- **Content-addressed Stage 0 caching:** Cache keys are derived deterministically as `SHA256(canonical_json({backbone_id, stage0_hparams}))[:16]`, avoiding redundant upstream computation on fixed local hardware.
- **Tamper-evident provenance logging:** `benchmarks/on_prem_enclave/audit_log.py` provides an append-only SHA-256 hash-chained JSONL log recording `eeipu_version`, `backbone_id`, `dataset_manifest_hash`, `model_weights_hash`, hyperparameters, stage runtimes, and validation outcomes, together with `verify_audit_log` and `verify_tamper_detection`.
- **Offline container template:** `benchmarks/on_prem_enclave/Dockerfile` runs as a non-root user and supports `--network=none` execution with read-only dataset mounts:

```bash
docker build -t eeipu-enclave-bench -f benchmarks/on_prem_enclave/Dockerfile .
docker run --rm --network=none \
  -v "$(pwd)/data:/workspace/data:ro" \
  -v "$(pwd)/results:/workspace/results" \
  eeipu-enclave-bench --budget-sec 120 --n-init 6 --seeds 0 1 2
```

For full architectural details and measured overhead, see the companion Zenodo Technical Note ([DOI: 10.5281/zenodo.24668779](https://doi.org/10.5281/zenodo.24668779)).
