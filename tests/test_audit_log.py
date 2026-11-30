"""Unit tests for the tamper-evident SHA-256 hash-chained audit logger."""

import json
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "on_prem_enclave"
sys.path.insert(0, str(BENCH_DIR))

from audit_log import (  # noqa: E402
    AuditLogger,
    verify_audit_log,
    verify_tamper_detection,
)


def test_audit_log_chain_and_tamper_detection(tmp_path):
    log_path = tmp_path / "trial.jsonl"
    logger = AuditLogger(log_path)

    for i in range(5):
        rec, write_ms = logger.log_iteration(
            acq_type="EEIPU",
            seed=0,
            iteration=i,
            hparams={"0__x": i, "1__lr": 1e-3},
            stage0_cache_hit=(i > 0),
            stage0_cache_key="abc123",
            stage_costs_sec=[0.002 if i > 0 else 1.5, 0.3],
            objective=0.8 + 0.01 * i,
            eeipu_version="1.0.0",
            backbone_id="test_backbone",
            dataset_manifest_hash="deadbeef",
            model_weights_hash=f"w{i}",
        )
        assert rec["seq"] == i
        assert write_ms >= 0.0

    ok, err = verify_audit_log(log_path)
    assert ok is True
    assert err is None
    assert verify_tamper_detection(log_path) is True


def test_audit_log_detects_deleted_line(tmp_path):
    log_path = tmp_path / "deleted.jsonl"
    logger = AuditLogger(log_path)
    for i in range(3):
        logger.log_iteration(
            acq_type="EI",
            seed=1,
            iteration=i,
            hparams={"0__x": i},
            stage0_cache_hit=False,
            stage0_cache_key="k",
            stage_costs_sec=[1.0, 0.2],
            objective=0.5,
        )

    # Remove the middle entry to simulate log truncation/deletion
    lines = log_path.read_text(encoding="utf-8").splitlines()
    log_path.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")

    ok, err = verify_audit_log(log_path)
    assert ok is False
    assert err is not None


def test_audit_log_resume_preserves_chain(tmp_path):
    log_path = tmp_path / "resume.jsonl"
    logger1 = AuditLogger(log_path)
    logger1.log_iteration(
        acq_type="EEIPU",
        seed=0,
        iteration=0,
        hparams={"0__x": 1},
        stage0_cache_hit=False,
        stage0_cache_key="k0",
        stage_costs_sec=[1.0, 0.2],
        objective=0.7,
    )

    logger2 = AuditLogger(log_path)
    logger2.log_iteration(
        acq_type="EEIPU",
        seed=0,
        iteration=1,
        hparams={"0__x": 1},
        stage0_cache_hit=True,
        stage0_cache_key="k0",
        stage_costs_sec=[0.002, 0.2],
        objective=0.75,
    )

    ok, err = verify_audit_log(log_path)
    assert ok is True
    assert err is None
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 2
    assert entries[1]["prev_hash"] == entries[0]["entry_hash"]
