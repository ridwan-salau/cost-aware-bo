# EEIPU: Memoization- and Cost-Aware Bayesian Optimization

**EEIPU** (*Expected Expected Improvement Per Unit Cost*) is an open-source Python library for tuning multi-stage machine learning, computer vision, and language-model pipelines under fixed compute budgets. It accompanies the paper [*Reducing Hyperparameter Tuning Costs in ML, Vision and Language Model Training Pipelines via Memoization-Awareness*](https://arxiv.org/abs/2411.03731) and is released under the **Apache-2.0** license.

- **PyPI:** [`pip install eeipu`](https://pypi.org/project/eeipu/)
- **Source & CI:** [github.com/ridwan-salau/cost-aware-bo](https://github.com/ridwan-salau/cost-aware-bo)
- **Software Release DOI (v1.0.0):** [`10.5281/zenodo.24670836`](https://doi.org/10.5281/zenodo.24670836)
- **On-Premises Technical Note DOI:** [`10.5281/zenodo.24668779`](https://doi.org/10.5281/zenodo.24668779)
- **Maintainer:** [Ridwan Salahuddeen](https://www.ridwan-salau.com/)

## Why EEIPU?

Multi-stage pipelines (e.g., data preparation or frozen backbone feature extraction in Stage 0, followed by downstream model training or adapter fine-tuning in Stage 1) spend most of their runtime in early stages. Conventional Bayesian optimization treats each run as an indivisible black box and repeats Stage 0 from scratch.

EEIPU combines two mechanisms in a single acquisition loop:

1. **Per-stage Gaussian Process cost models** learned online from observed stage runtimes.
2. **Memoization-aware prefix optimization** over a deduplicated pool of top-performing cached prefixes, steering evaluations toward high-value candidates that skip redundant upstream computation.

## Key Results

| Benchmark | Measured Result | Source |
|---|---|---|
| Real-world ML, Vision & T5 pipelines | **+103%** more candidates evaluated (same budget); **+108%** greater post-warm-up validation improvement | [arXiv:2411.03731](https://arxiv.org/abs/2411.03731) |
| Clean-room on-premises ResNet-18 (CIFAR-10, 120s budget) | **+180.6%** more candidates than EI (`116.0` vs. `41.3`); **84.93%** vs. **82.33%** val. accuracy; `78.7%` cache hit rate | [Zenodo Technical Note](https://doi.org/10.5281/zenodo.24668779) |
| Clean-room on-premises ViT-B/16 (CIFAR-10, 120s budget) | **16.3x** more candidates than EI (`184.7` vs. `11.3`); **94.56%** vs. **92.44%** val. accuracy; `94.2%` cache hit rate | [Zenodo Technical Note](https://doi.org/10.5281/zenodo.24668779) |

## Installation

```bash
pip install eeipu
```

Optional Weights & Biases logging:

```bash
pip install "eeipu[wandb]"
```
