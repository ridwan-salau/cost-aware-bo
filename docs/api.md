# API Reference

## `EEIPUOptimizer`

```python
from eeipu import EEIPUOptimizer
```

High-level ask-and-tell optimizer wrapping `cost_aware_bo` for multi-stage pipelines.

### Constructor Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `search_space` | `dict[str, dict]` | *(required)* | Maps `"<stage_idx>__<param_name>"` to `{"lower": ..., "upper": ..., "dtype": "float" \| "int"}`. |
| `n_init` | `int` | `5` | Number of independent random warm-up evaluations before fitting GPs. |
| `total_budget` | `float \| None` | `None` | Total compute budget for cost cooling. If `None`, cost cooling is disabled. |
| `acq_type` | `str` | `"EEIPU"` | Acquisition function: `"EEIPU"`, `"EI"`, `"EIPS"`, `"CArBO"`, `"MS_CArBO"`. |
| `n_prefixes` | `int` | `5` | Maximum number of distinct top-scoring prefixes evaluated per iteration. |
| `epsilon` | `float` | `1e-2` | Residual cost assigned to memoized stages during acquisition evaluation. |
| `cost_samples` | `int` | `500` | Monte Carlo samples used to estimate expected inverse cost. |
| `seed` | `int` | `42` | Random seed for reproducible warm-up and acquisition optimization. |
| `device` | `str \| None` | `None` | PyTorch device (`"cpu"` or `"cuda"`). Auto-detected when `None`. |

### Methods

- **`suggest() -> dict[str, float | int]`** — Returns the next hyperparameter dictionary to evaluate. Sets `optimizer.last_n_memoised` to the number of memoized stages selected.
- **`observe(hparams, objective, stage_costs, budget_cost=None) -> None`** — Records the observed objective (to maximize) and per-stage compute costs. When `budget_cost` is provided, it is added to `consumed_budget` instead of `sum(stage_costs)`.
- **`best() -> tuple[dict[str, float], float]`** — Returns `(best_hparams, best_objective)` observed so far.

## Backwards-Compatible Functional API

The legacy functions used in the original paper scripts (`stacking/`, `segmentation/`, `t5_fine_tuning/`) remain exported from both `eeipu` and `cost_aware_bo`:

- `generate_hps(dataset, hp_sampling_range, iteration, params, exp_name, trial, consumed_budget=None, acq_type="EEIPU")`
- `update_dataset_new_run(dataset, new_hp_dict, new_stg_costs, new_obj, x_bounds, acqf, dtype=torch.float64, device=None)`
- `log_metrics(dataset, logging_metadata, exp_name, verbose=False, iteration=None, trial=None, acqf=None, eta=None)`
- `read_json(filename)`
