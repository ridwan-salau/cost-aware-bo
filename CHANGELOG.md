# Changelog

All notable changes to this project are documented in this file.

## [1.0.0] - 2026-11

### Added
- High-level `EEIPUOptimizer` ask-and-tell API (`suggest`, `observe`, `best`) in `cost_aware_bo/api.py` and `eeipu` package alias.
- Apache-2.0 `LICENSE`, `CITATION.cff`, `AUTHORS.md`, `CONTRIBUTING.md`, and GitHub Actions CI workflow.
- Clean-room on-premises and enclave reference benchmark (`benchmarks/on_prem_enclave/`) supporting ResNet-18 and ViT-B/16 on public CIFAR-10 with disk-backed SHA-256 prefix caching, append-only hash-chained provenance audit logging (`AuditLogger`, `verify_audit_log`, `verify_tamper_detection`), offline Dockerfile template, and PGFPlots visualization script.
- Automated unit and integration test suite in `tests/`.

### Fixed
- Full compatibility with modern BoTorch (`>=0.18`) and PyTorch (`>=2.0`): replaced forked BoTorch 0.8.3 optimizer with `_MemoizedAcqWrapper` + native `botorch.optim.optimize_acqf(..., fixed_features=...)`, migrated `fit_gpytorch_model` to `fit_gpytorch_mll`, and updated `SobolQMCNormalSampler` to accept `torch.Size`.
- Fixed search-space normalization (`bounds["x_cube"]`) to use declared `[lower, upper]` bounds instead of observed data min/max, allowing BO to explore the full search space.
- Fixed warm-up sampling to use independent RNG draws per parameter seeded by `rand_seed`, and deduplicated top-$k$ cached prefixes in `generate_prefix_pool`.
- Made `wandb` optional and auto-detected CPU/CUDA devices for offline and on-premises execution.
