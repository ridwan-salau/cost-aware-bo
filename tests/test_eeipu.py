"""Unit and integration tests for eeipu / cost_aware_bo."""

import pytest

torch = pytest.importorskip("torch")
botorch = pytest.importorskip("botorch")

from cost_aware_bo.functions.processing_funcs import (  # noqa: E402
    generate_prefix_pool,
    normalize,
    standardize,
    unnormalize,
)
from eeipu import (  # noqa: E402
    EEIPUOptimizer,
    __version__,
    generate_hps,
    log_metrics,
    update_dataset_new_run,
)


def test_version():
    assert __version__ == "1.0.0"


def test_empty_search_space_raises():
    with pytest.raises(ValueError, match="non-empty"):
        EEIPUOptimizer(search_space={})


def test_best_before_observe_raises():
    opt = EEIPUOptimizer(
        search_space={"0__x": {"lower": 0.0, "upper": 1.0, "dtype": "float"}},
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="No observations"):
        opt.best()


def test_eeipu_optimizer_warmup_and_bo_step():
    search_space = {
        "0__x1": {"lower": 0.0, "upper": 1.0, "dtype": "float"},
        "0__x2": {"lower": 0.0, "upper": 1.0, "dtype": "float"},
        "1__x3": {"lower": 1, "upper": 5, "dtype": "int"},
    }
    opt = EEIPUOptimizer(
        search_space=search_space,
        n_init=3,
        total_budget=50.0,
        acq_type="EEIPU",
        cost_samples=32,
        n_prefixes=2,
        seed=42,
        device="cpu",
    )

    first_hp = None
    for i in range(6):
        hps = opt.suggest()
        assert set(hps.keys()) == {"0__x1", "0__x2", "1__x3"}
        assert 0.0 <= hps["0__x1"] <= 1.0
        assert 0.0 <= hps["0__x2"] <= 1.0
        assert 1 <= hps["1__x3"] <= 5
        if i == 0:
            first_hp = hps
            # Warm-up parameters must be drawn independently (not collinear)
            assert hps["0__x1"] != hps["0__x2"]
        obj = -((hps["0__x1"] - 0.5) ** 2) - 0.01 * (hps["1__x3"] - 3) ** 2
        opt.observe(hps, objective=obj, stage_costs=[1.5, 0.5 * hps["1__x3"]])

    # Ensure bounds["x_cube"] uses declared search-space bounds [0, 1], [0, 1], [1, 5]
    x_cube = opt.dataset["x_cube_bounds"]
    assert torch.allclose(
        x_cube[0].cpu(), torch.tensor([0.0, 0.0, 1.0], dtype=torch.double)
    )
    assert torch.allclose(
        x_cube[1].cpu(), torch.tensor([1.0, 1.0, 5.0], dtype=torch.double)
    )

    # Ensure different seeds produce distinct warm-up draws
    opt2 = EEIPUOptimizer(
        search_space=search_space, n_init=3, acq_type="EEIPU", seed=99, device="cpu"
    )
    assert opt2.suggest()["0__x1"] != first_hp["0__x1"]

    best_hps, best_obj = opt.best()
    assert set(best_hps.keys()) == {"0__x1", "0__x2", "1__x3"}
    assert isinstance(best_obj, float)


@pytest.mark.parametrize("acq_type", ["EI", "EIPS", "CArBO"])
def test_other_acquisition_functions(acq_type):
    search_space = {
        "0__x1": {"lower": 0.0, "upper": 10.0, "dtype": "float"},
        "1__x2": {"lower": 1, "upper": 5, "dtype": "int"},
    }
    opt = EEIPUOptimizer(
        search_space=search_space,
        n_init=2,
        total_budget=20.0,
        acq_type=acq_type,
        cost_samples=16,
        seed=7,
        device="cpu",
    )
    for _ in range(4):
        hps = opt.suggest()
        opt.observe(
            hps,
            objective=-abs(hps["0__x1"] - 5.0),
            stage_costs=[2.0, 0.5],
            budget_cost=0.6,
        )
    assert opt.consumed_budget == pytest.approx(2.4)
    _, best_obj = opt.best()
    assert isinstance(best_obj, float)


def test_constant_objective_and_cost_do_not_nan():
    search_space = {
        "0__x1": {"lower": 0.0, "upper": 1.0, "dtype": "float"},
        "1__x2": {"lower": 0.0, "upper": 1.0, "dtype": "float"},
    }
    opt = EEIPUOptimizer(
        search_space=search_space,
        n_init=2,
        total_budget=10.0,
        acq_type="EEIPU",
        cost_samples=16,
        seed=3,
        device="cpu",
    )
    for _ in range(3):
        hps = opt.suggest()
        opt.observe(hps, objective=0.5, stage_costs=[1.0, 1.0])
        assert not torch.isnan(opt.dataset["y"]).any()
        assert not torch.isnan(opt.dataset["c_bounds"]).any()


def test_normalize_and_standardize_zero_span():
    x = torch.tensor([[2.0, 5.0], [2.0, 5.0]], dtype=torch.double)
    b = torch.tensor([[2.0, 5.0], [2.0, 5.0]], dtype=torch.double)
    xn = normalize(x, bounds=b)
    assert not torch.isnan(xn).any()
    assert torch.allclose(unnormalize(xn, bounds=b), x)

    y = torch.tensor([[3.0], [3.0]], dtype=torch.double)
    yb = torch.tensor([[3.0], [0.0]], dtype=torch.double)
    ys = standardize(y, bounds=yb)
    assert not torch.isnan(ys).any()


def test_prefix_pool_deduplicates():
    X = torch.tensor(
        [
            [0.2, 0.1],
            [0.2, 0.9],
            [0.2, 0.5],
            [0.8, 0.3],
        ],
        dtype=torch.double,
    )
    Y = torch.tensor([[0.9], [0.85], [0.8], [0.7]], dtype=torch.double)
    params = {"n_init_data": 2, "n_prefixes": 2, "h_ind": [[0], [1]]}
    pool = generate_prefix_pool(X, Y, "EEIPU", params)
    # Expect: [] (uncached), [[0.2]], [[0.8]] -> 3 distinct entries (not duplicated [0.2])
    assert len(pool) == 3
    assert pool[0] == []


def test_offline_log_metrics_writes_csv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opt = EEIPUOptimizer(
        search_space={
            "0__a": {"lower": 0.0, "upper": 1.0, "dtype": "float"},
            "1__b": {"lower": 0.0, "upper": 1.0, "dtype": "float"},
        },
        n_init=1,
        device="cpu",
    )
    hps = opt.suggest()
    opt.observe(hps, objective=0.75, stage_costs=[1.0, 0.5])
    log_metrics(
        opt.dataset,
        logging_metadata={"n_memoised": 0},
        exp_name="unit_test_exp",
        verbose=False,
        iteration=0,
        trial=0,
        acqf="EEIPU",
        eta=1.0,
    )
    csv_file = tmp_path / "experiment_logs" / "unit_test_exp" / "EEIPU_trial_0.csv"
    assert csv_file.exists()


def test_legacy_api_exports():
    assert callable(generate_hps)
    assert callable(update_dataset_new_run)
