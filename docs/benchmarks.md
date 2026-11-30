# Benchmarks & Citation

## Clean-Room On-Premises Benchmarks (Public CIFAR-10, 120s Budget, Apple M1, Seeds 0–2)

| Backbone | Method | Candidates | Best Val. Acc. (%) | Stage 0 Hits | Hit Rate | Cache Disk (MB) |
|---|---|---:|---:|---:|---:|---:|
| ResNet-18 | `RAND` | `54.7 ± 3.2` | `82.60 ± 0.40` | `0.0` | `0.0%` | `0.0` |
| ResNet-18 | `EI` | `41.3 ± 7.5` | `82.33 ± 0.99` | `0.0` | `0.0%` | `0.0` |
| ResNet-18 | `EI_CACHE` | `43.3 ± 3.2` | `82.27 ± 1.29` | `2.7` | `6.2%` | `128.8` |
| ResNet-18 | **`EEIPU`** | **`116.0 ± 21.6`** | **`84.93 ± 0.64`** | **`91.3`** | **`78.7%`** | **`74.8`** |
| ViT-B/16 | `RAND` | `12.0 ± 1.0` | `92.33 ± 0.33` | `0.0` | `0.0%` | `0.0` |
| ViT-B/16 | `EI` | `11.3 ± 0.6` | `92.44 ± 0.19` | `0.0` | `0.0%` | `0.0` |
| ViT-B/16 | `EI_CACHE` | `13.3 ± 0.6` | `92.56 ± 0.19` | `0.0` | `0.0%` | `33.8` |
| ViT-B/16 | **`EEIPU`** | **`184.7 ± 62.7`** | **`94.56 ± 0.69`** | **`174.0`** | **`94.2%`** | **`25.3`** |

All 24 trial audit logs across both backbones passed `verify_audit_log` and `verify_tamper_detection` (100%).

## Citation

If you use `eeipu` in your research, please cite the accompanying paper and software release:

```bibtex
@article{essofi2024reducing,
  title={Reducing Hyperparameter Tuning Costs in ML, Vision and Language Model Training Pipelines via Memoization-Awareness},
  author={Essofi, Abdelmajid and Salahuddeen, Ridwan and Nwadike, Munachiso and Zhalieva, Elnura and Zhang, Kun and Xing, Eric P. and Neiswanger, Willie and Ho, Qirong},
  journal={arXiv preprint arXiv:2411.03731},
  year={2024}
}

@software{salahuddeen2026eeipu,
  author={Salahuddeen, Ridwan and Essofi, Abdelmajid},
  title={EEIPU: Memoization- and Cost-Aware Bayesian Optimization for Multi-Stage ML Pipelines},
  version={1.0.0},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.24670836}
}
```
