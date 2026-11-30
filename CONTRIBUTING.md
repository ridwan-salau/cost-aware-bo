# Contributing to EEIPU (`cost-aware-bo`)

Thank you for your interest in contributing to **EEIPU**!

## Reporting Issues

- Open an issue at [GitHub Issues](https://github.com/ridwan-salau/cost-aware-bo/issues).
- Please include your Python, PyTorch, and BoTorch versions, a minimal reproducible snippet, and the full traceback.

## Development Setup

```bash
git clone https://github.com/ridwan-salau/cost-aware-bo.git
cd cost-aware-bo
pip install -e ".[dev]"
pytest -v
```

## Running the Clean-Room Benchmark

```bash
cd benchmarks/on_prem_enclave
pip install torchvision
python run_benchmark.py --budget-sec 120 --n-init 6 --seeds 0 1 2
```

## Pull Request Guidelines

1. Fork the repository and create a feature branch from `master`.
2. Add or update unit tests in `tests/` for any bug fix or new feature.
3. Confirm `pytest -v` passes locally and the package builds cleanly (`python -m build && twine check dist/*`).
4. Keep commits focused and descriptive. All contributions are licensed under the [Apache License, Version 2.0](LICENSE).

## Code of Conduct

Please keep all discussions respectful, constructive, and focused on technical merit.
