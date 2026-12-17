import json

import pytest
import torch

import qah.cli
from qah.cli import main
from qah.heads import HEADS, build_head, check_pair_budget
from qah.heads.qfm import QFMHead


def test_build_all_heads():
    assert {name: type(build_head(name)).__name__ for name in HEADS} == {
        "cfm": "CFMHead", "qfm": "QFMHead", "car": "CARHead", "qbm": "QBMHead",
    }


def test_pair_budgets_matched():
    assert check_pair_budget() == {"cfm": (294, 292), "car": (451, 432)}


def test_pair_budget_guard_raises(monkeypatch):
    monkeypatch.setitem(qah.heads._QUANTUM_KWARGS, "qfm", {"n_layers": 8})
    monkeypatch.setitem(qah.heads._CLASSICAL_WIDTH_OVERRIDE, "cfm", 10)
    with pytest.raises(ValueError):
        check_pair_budget()


def rows(path):
    return [json.loads(line) for line in open(path)]


def train_quick(tmp_path, head):
    main(["train", "--head", head, "--clearance", "0.4", "--seed", "0", "--steps", "5",
          "--runs-dir", str(tmp_path)])
    return tmp_path / f"{head}_c0.4_s0.pt"


def test_train_eval_rows(tmp_path):
    out = tmp_path / "eval.jsonl"
    for head, expected in (("qfm", 20), ("cfm", 4), ("car", 1)):
        ckpt = train_quick(tmp_path, head)
        main(["eval", "--ckpt", str(ckpt), "--episodes-per-start", "2", "--out", str(out)])
        got = [r for r in rows(out) if r["head"] == head]
        assert len(got) == expected
    row = next(r for r in rows(out) if r["head"] == "qfm" and r["shots"] == 16 and r["n_steps"] == 8)
    assert row["circuit_executions_per_action"] == 128
    assert row["head_params"] == 292 and row["encoder_params"] == 360
    assert row["two_qubit_gates"] == 16
    for key in ("clearance", "seed", "success_rate", "collision_rate", "timeout_rate", "route_js",
                "n_starts_unlabeled", "up_rate", "seconds_per_action", "circuit_depth",
                "classical_forward_passes_per_action", "n_qubits"):
        assert key in row
    assert any(r["head"] == "qfm" and r["shots"] is None for r in rows(out))


def test_eval_expert_policies(tmp_path):
    out = tmp_path / "eval.jsonl"
    for policy in ("expert", "expert-quantized"):
        main(["eval", "--policy", policy, "--clearance", "0.15", "--episodes-per-start", "4",
              "--out", str(out)])
    got = rows(out)
    assert [r["head"] for r in got] == ["expert", "expert-quantized"]
    assert all(r["success_rate"] == 1.0 for r in got)


def test_sweep_resumes(tmp_path, monkeypatch):
    calls = []
    real = qah.cli.train

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(qah.cli, "train", counted)
    out = tmp_path / "eval.jsonl"
    argv = ["sweep", "--heads", "car", "--clearances", "0.4", "--seeds", "0", "--steps", "2",
            "--episodes-per-start", "1", "--runs-dir", str(tmp_path), "--out", str(out)]
    main(argv)
    first = rows(out)
    assert len(calls) == 1 and len(first) == 3
    main(argv)
    assert len(calls) == 1 and rows(out) == first


def test_rows_record_training_and_episode_counts(tmp_path):
    out = tmp_path / "eval.jsonl"
    ckpt = train_quick(tmp_path, "car")
    main(["eval", "--ckpt", str(ckpt), "--episodes-per-start", "2", "--out", str(out)])
    row = rows(out)[0]
    assert row["train_steps"] == 5 and row["episodes_per_start"] == 2


def test_new_episode_count_is_not_treated_as_done(tmp_path):
    out = tmp_path / "eval.jsonl"
    ckpt = train_quick(tmp_path, "car")
    for episodes in ("1", "2"):
        main(["eval", "--ckpt", str(ckpt), "--episodes-per-start", episodes, "--out", str(out)])
    assert len(rows(out)) == 2


def test_sweep_refuses_checkpoint_with_other_training_length(tmp_path):
    base = ["sweep", "--heads", "car", "--clearances", "0.4", "--seeds", "0",
            "--episodes-per-start", "1", "--runs-dir", str(tmp_path),
            "--out", str(tmp_path / "e.jsonl")]
    main(base + ["--steps", "2"])
    with pytest.raises(ValueError, match="steps"):
        main(base + ["--steps", "3"])


def test_sweep_refuses_unmatched_budget(tmp_path, monkeypatch):
    monkeypatch.setitem(qah.heads._QUANTUM_KWARGS, "qfm", {"n_layers": 8})
    monkeypatch.setitem(qah.heads._CLASSICAL_WIDTH_OVERRIDE, "cfm", 10)
    with pytest.raises(ValueError):
        main(["sweep", "--heads", "cfm", "--clearances", "0.4", "--seeds", "0",
              "--runs-dir", str(tmp_path), "--out", str(tmp_path / "e.jsonl")])


def test_eval_accepts_nonstandard_shots_and_steps(tmp_path):
    ckpt = train_quick(tmp_path, "qfm")
    out = tmp_path / "new.jsonl"
    main(["eval", "--ckpt", str(ckpt), "--steps", "3", "--shots", "32",
          "--episodes-per-start", "1", "--out", str(out)])
    got = rows(out)
    assert len(got) == 1
    assert got[0]["circuit_executions_per_action"] == 96


@pytest.mark.parametrize("steps,shots", [((0,), (32,)), ((2,), (0,)), ((), (32,))])
def test_invalid_sampling_budgets_raise(steps, shots):
    with pytest.raises(ValueError):
        qah.cli.sample_configs("qfm", steps, shots)
