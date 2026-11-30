---
title: 'eeipu: Memoization- and Cost-Aware Bayesian Optimization for Multi-Stage Machine Learning Pipelines'
tags:
  - Python
  - Bayesian optimization
  - hyperparameter optimization
  - cost-aware optimization
  - memoization
  - machine learning pipelines
authors:
  - name: Ridwan Salahuddeen
    corresponding: true
    affiliation: 1
  - name: Abdelmajid Essofi
    affiliation: 2
affiliations:
  - name: Independent Researcher, Atlanta, GA, USA
    index: 1
  - name: Mohamed bin Zayed University of Artificial Intelligence (MBZUAI), Abu Dhabi, UAE
    index: 2
date: 24 November 2026
bibliography: paper.bib
---

# Summary

Modern machine learning, computer vision, and language-model workflows are typically structured as multi-stage pipelines comprising data preparation, feature extraction, model training, and evaluation. Tuning hyperparameters across all stages of such pipelines is computationally expensive. `eeipu` is an open-source Python package built on PyTorch [@paszke2019pytorch] and BoTorch [@balandat2020botorch] that implements Expected Expected Improvement Per Unit Cost (EEIPU) [@essofi2024reducing], a memoization- and cost-aware Bayesian optimization algorithm. `eeipu` fits per-stage Gaussian Process cost surrogates alongside the objective surrogate and optimizes over both fresh hyperparameter configurations and a deduplicated pool of top-performing cached prefixes, enabling practitioners to evaluate more candidate settings within a fixed compute budget.

# Statement of Need

General-purpose hyperparameter optimization libraries such as Optuna [@akiba2019optuna] and standard BoTorch acquisition functions treat each pipeline evaluation as an indivisible black box with uniform or monolithic evaluation cost. In multi-stage training pipelines, however, early stages (such as preprocessing, tokenization, or frozen backbone feature extraction) often dominate runtime and can be memoized on disk when upstream hyperparameters match a prior run.

Cost-aware Bayesian optimization methods such as EIPS [@snoek2012practical] and CArBO [@lee2020cost] account for heterogeneous evaluation costs but do not exploit intermediate stage caching across trials. When compute budgets are fixed—particularly on local workstations, academic servers, or air-gapped on-premises and enclave environments where data cannot be uploaded to commercial cloud services—ignoring stage-level memoization wastes substantial compute repeating upstream work. `eeipu` fills this gap by providing a lightweight, offline-capable Python library that jointly models stage-wise execution costs and prefix cache reuse.

# Software Architecture and Functionality

`eeipu` exposes both a high-level ask-and-tell interface (`EEIPUOptimizer`) and backwards-compatible functional helpers (`generate_hps`, `update_dataset_new_run`, `log_metrics`) supporting multiple acquisition strategies (`EEIPU`, `EI`, `EIPS`, `CArBO`, `MS_CArBO`, and `LaMBO`).

Key design features include:

- **Ask-and-tell workflow (`EEIPUOptimizer`):** Users declare a stage-indexed search space (`"<stage_idx>__<param_name>"`), call `suggest()` to obtain the next candidate, and call `observe(hparams, objective, stage_costs, budget_cost=...)` to update the objective and stage-cost Gaussian Processes while tracking actual wall-clock budget separately from uncached stage costs.
- **Native BoTorch integration:** Candidate optimization wraps `(X, delta, curr_iter)` memoized acquisition functions and delegates directly to `botorch.optim.optimize_acqf` with `fixed_features` for cached prefix dimensions, ensuring compatibility with modern BoTorch (`>=0.18`) and PyTorch (`>=2.0`).
- **Offline and reproducible execution:** External experiment tracking (`wandb`) is strictly optional, devices (`cpu` / `cuda`) are auto-detected, and an accompanying clean-room benchmark suite (`benchmarks/on_prem_enclave/`) provides content-addressed SHA-256 disk caching, an append-only hash-chained JSONL provenance audit log, and an offline container template.

# Benchmarks

Across real-world stacking, semantic-segmentation, and T5 fine-tuning pipelines reported in @essofi2024reducing, EEIPU evaluated an average of 103% more hyperparameter candidates within the same budget and achieved 108% greater post-warm-up validation improvement compared to competing baselines. In the included clean-room on-premises benchmarks (`benchmarks/on_prem_enclave/`, documented in @salahuddeen2026note) on public CIFAR-10 under a 120-second local compute budget on Apple M1 hardware (3 seeds), `EEIPUOptimizer` evaluated 116.0 +/- 21.6 candidates versus 41.3 +/- 7.5 for `LogExpectedImprovement` (+180.6%) with 84.93% versus 82.33% validation accuracy on ResNet-18, and 184.7 +/- 62.7 candidates versus 11.3 +/- 0.6 (16.3x) with 94.56% versus 92.44% validation accuracy on ViT-B/16, while verifying 100% hash-chain integrity and tamper detection across all 24 trial logs. The v1.0.0 release is archived on Zenodo (DOI `10.5281/zenodo.24670836`) and published on PyPI (`eeipu`).

# Acknowledgements

We thank Munachiso Nwadike, Elnura Zhalieva, Kun Zhang, Eric P. Xing, Willie Neiswanger, and Qirong Ho for their research collaboration and contributions to the underlying EEIPU methodology [@essofi2024reducing].

# References
