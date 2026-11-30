# Quick Start & End-to-End Example

## Minimal Ask-and-Tell Loop

Search-space keys follow the convention `"<stage_index>__<param_name>"` (starting at stage `0`):

```python
from eeipu import EEIPUOptimizer

search_space = {
    "0__chunk_size": {"lower": 128, "upper": 512, "dtype": "int"},
    "1__lr": {"lower": 1e-4, "upper": 1e-2, "dtype": "float"},
    "1__epochs": {"lower": 1, "upper": 5, "dtype": "int"},
}

optimizer = EEIPUOptimizer(
    search_space=search_space,
    n_init=5,
    total_budget=100.0,
    acq_type="EEIPU",
    seed=42,
)

for _ in range(12):
    hps = optimizer.suggest()

    # Replace with your multi-stage pipeline + Stage 0 disk cache
    stage0_cost = 2.0
    stage1_cost = 0.4 * hps["1__epochs"]
    objective = -(hps["1__lr"] - 1e-3) ** 2 - 1e-6 * (hps["0__chunk_size"] - 256) ** 2

    optimizer.observe(
        hps,
        objective=objective,
        stage_costs=[stage0_cost, stage1_cost],
    )

best_hps, best_obj = optimizer.best()
print("Best hyperparameters:", best_hps)
print("Best objective:", best_obj)
```

## Separating Actual Wall-Clock Budget from Uncached Stage Costs

When a Stage 0 prefix hits your cache, pass the **uncached** Stage 0 compute time in `stage_costs` (keeping the Stage 0 cost GP calibrated) and the **actual** elapsed wall-clock time in `budget_cost`:

```python
optimizer.observe(
    hps,
    objective=val_acc,
    stage_costs=[uncached_stage0_sec, stage1_sec],
    budget_cost=actual_stage0_sec + stage1_sec,
)
```

## End-to-End Vision Pipeline Example (ResNet-18 & ViT-B/16)

See `benchmarks/on_prem_enclave/` in the repository for a complete, offline two-stage PyTorch/torchvision pipeline with content-addressed SHA-256 disk caching and hash-chained audit logging:

```bash
git clone https://github.com/ridwan-salau/cost-aware-bo.git
cd cost-aware-bo/benchmarks/on_prem_enclave
pip install -e ../.. torchvision
python run_benchmark.py --backbone vit_b_16 --val-samples 300 --budget-sec 120 --n-init 4 --seeds 0 1 2
```
