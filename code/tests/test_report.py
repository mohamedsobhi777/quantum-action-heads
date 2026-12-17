import json
import math

import pytest
from matplotlib.collections import PathCollection

from qah.cli import main
from qah.report import aggregate, draw_vs_executions, fixed_settings, load_rows, resource_rows


def row(head="qfm", seed=0, success=0.5, n_steps=4, shots=64, clearance=0.25, **extra):
    base = {
        "head": head, "clearance": clearance, "seed": seed, "n_steps": n_steps, "shots": shots,
        "success_rate": success, "collision_rate": 1 - success, "timeout_rate": 0.0,
        "route_js": 0.1, "route_js_floor": 0.01, "route_js_blind": 0.025, "labeled_per_start": 32.0,
        "n_starts_unlabeled": 0, "n_starts_excluded": 0, "up_rate": 0.5,
        "seconds_per_action": 1e-4,
        "head_params": 292, "encoder_params": 360, "n_qubits": 4, "circuit_depth": 20,
        "two_qubit_gates": 16, "classical_forward_passes_per_action": n_steps,
        "circuit_executions_per_action": None if shots is None else n_steps * shots,
    }
    return {**base, **extra}


def test_aggregate_mean_std():
    out = aggregate([row(seed=s, success=v) for s, v in enumerate((0.2, 0.4, 0.6))])
    assert len(out) == 1
    assert out[0]["success_rate_mean"] == pytest.approx(0.4)
    assert out[0]["success_rate_std"] == pytest.approx(0.2)
    assert out[0]["n_seeds"] == 3


def test_aggregate_single_seed():
    out = aggregate([row()])
    assert out[0]["success_rate_std"] == 0.0 and out[0]["n_seeds"] == 1


def test_aggregate_ignores_nan_route_js():
    out = aggregate([row(seed=0, route_js=float("nan")), row(seed=1, route_js=0.2)])
    assert out[0]["route_js_mean"] == pytest.approx(0.2)


def test_aggregate_keeps_settings_separate():
    out = aggregate([row(shots=16), row(shots=None), row(clearance=0.4)])
    assert len(out) == 3


def test_fixed_settings_do_not_select_on_results():
    rows = aggregate([row(head="cfm", n_steps=2, shots=None, success=0.9),
                      row(head="cfm", n_steps=8, shots=None, success=0.5),
                      row(n_steps=8, shots=1024), row(n_steps=8, shots=None),
                      row(n_steps=8, shots=64, success=0.99),
                      row(head="car", n_steps=1, shots=None)])
    chosen = {(r["head"], r["n_steps"], r["shots"]) for r in fixed_settings(rows)}
    assert chosen == {("cfm", 8, None), ("qfm", 8, 1024), ("qfm", 8, None), ("car", 1, None)}


def test_aggregate_reports_seeds_behind_route_js():
    out = aggregate([row(seed=0, route_js=float("nan"), n_starts_excluded=16),
                     row(seed=1, route_js=0.2, n_starts_excluded=4),
                     row(seed=2, route_js=float("nan"), n_starts_excluded=16)])
    assert out[0]["n_seeds"] == 3
    assert out[0]["route_js_n_seeds"] == 1
    assert out[0]["n_starts_excluded_mean"] == 12
    assert math.isnan(out[0]["route_js_std"])


def test_resource_rows_label_shots_by_head():
    rows = aggregate([row(shots=None), row(shots=64),
                      row(head="qbm", n_steps=1, shots=None, circuit_executions_per_action=1),
                      row(head="car", n_steps=1, shots=None), row(head="cfm", shots=None)])
    labels = {(r["head"], r["shots"], r["euler steps"]) for r in resource_rows(rows)}
    assert labels == {("qfm", "exact", 4), ("qfm", 64, 4), ("qbm", 1, "n/a"),
                      ("car", "n/a", "n/a"), ("cfm", "n/a", 4)}


def write_rows(path):
    rows = []
    for clearance in (0.4, 0.25):
        for n in (1, 2, 4, 8):
            rows.append(row(head="cfm", n_steps=n, shots=None, clearance=clearance,
                            circuit_executions_per_action=0))
            for s in (16, 64, 256, 1024, None):
                for seed in (0, 1):
                    rows.append(row(n_steps=n, shots=s, clearance=clearance, seed=seed,
                                    success=0.5 + seed / 10))
        rows.append(row(head="car", n_steps=1, shots=None, clearance=clearance))
        rows.append(row(head="qbm", n_steps=1, shots=None, clearance=clearance,
                        route_js=float("nan")))
        rows.append(row(head="expert", n_steps=1, shots=None, clearance=clearance))
        rows.append(row(head="expert-quantized", n_steps=1, shots=None, clearance=clearance))
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return rows


def test_exact_points_sit_in_their_own_labelled_column(tmp_path):
    write_rows(tmp_path / "e.jsonl")
    fig = draw_vs_executions(aggregate(load_rows(tmp_path / "e.jsonl")), "success_rate", "Success")
    ax = fig.axes[0]
    stars = [c for c in ax.collections if isinstance(c, PathCollection)]
    xs = {float(x) for c in stars for x, _ in c.get_offsets()}
    assert len(xs) == 1
    assert xs.pop() > 8 * 1024
    assert "exact" in [t.get_text() for t in ax.get_xticklabels()]


def test_load_rows(tmp_path):
    written = write_rows(tmp_path / "e.jsonl")
    assert len(load_rows(tmp_path / "e.jsonl")) == len(written)


def test_report_writes_files(tmp_path):
    write_rows(tmp_path / "e.jsonl")
    out = tmp_path / "report"
    main(["report", str(tmp_path / "e.jsonl"), "--out", str(out)])
    names = {p.name for p in out.iterdir()}
    assert names == {"summary.csv", "resources.csv", "success_vs_executions.png",
                     "route_js_vs_executions.png", "outcomes.png"}
    assert "simulator seconds per action" in (out / "resources.csv").read_text()


def test_training_lengths_and_evaluation_sizes_are_separate():
    rows = [row(train_steps=3000, episodes_per_start=32),
            row(train_steps=6000, episodes_per_start=32),
            row(train_steps=3000, episodes_per_start=64)]
    out = aggregate(rows)
    assert len(out) == 3
    assert all(r["n_seeds"] == 1 for r in out)


def test_duplicate_seed_is_rejected():
    with pytest.raises(ValueError, match="duplicate seed"):
        aggregate([row(), row()])


def test_model_resources_cannot_be_silently_mixed():
    with pytest.raises(ValueError, match="resources"):
        aggregate([row(seed=0), row(seed=1, head_params=1000)])
