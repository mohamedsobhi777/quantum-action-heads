"""Audit saved extension evidence without rerunning a policy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'code/results/extension-reproduction'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    report = {}
    for stage, count in [('matched', 180), ('validation', 150), ('confirmatory', 90)]:
        rows = [json.loads(line) for line in (DATA / f'{stage}.jsonl').read_text().splitlines()]
        assert len(rows) == count == len({r['evaluation_id'] for r in rows})
        episodes, contacts = 0, 0
        for row in rows:
            path = ROOT / row['trace_path']
            with np.load(path) as trace, np.load(path.with_name(path.stem + '-cost.npz')) as cost:
                status = trace['final_status']; n = len(status)
                episodes += n
                assert n == len(row['per_start']) * 32
                assert np.isin(status, [1, 2, 3]).all()
                assert np.array_equal(trace['status'][-1], status)
                assert np.array_equal(trace['route'][-1], trace['crossing_route'])
                assert np.array_equal(trace['collision_kind'] > 0, status == 2)
                assert np.isfinite(trace['collision_contact'][status == 2]).all()
                assert np.isnan(trace['collision_contact'][status != 2]).all()
                contacts += int((status == 2).sum())
                assert trace['active'].sum() == row['n_policy_calls'] == len(cost['action_shots'])
                assert np.array_equal(trace['active'].sum(axis=0), cost['calls_per_episode'])
                assert cost['action_shots'].sum() == cost['episode_shots'].sum()
                assert cost['episode_shots'].sum() == row['total_pilot_shots'] + row['total_production_shots']
                assert np.isfinite(trace['proposed_chunks'][trace['active']]).all()
                assert abs(row['success_rate'] - (status == 1).mean()) < 1e-12
                for i, start in enumerate(row['per_start']):
                    mask = trace['start_idx'] == i
                    assert start['success'] == ((status == 1) & mask).sum()
                    assert start['collision'] == ((status == 2) & mask).sum()
                    assert start['timeout'] == ((status == 3) & mask).sum()
                    assert start['crossing_counts'] == [int(((trace['crossing_route'] == r) & mask).sum()) for r in (-1, 0, 1)]
                    assert start['initial_counts'] == [int(((trace['first_choice'] == r) & mask).sum()) for r in (-1, 0, 1)]
                if row['action_shots'] is not None:
                    assert np.isclose(row['action_shots']['mean'], cost['action_shots'].mean())
                    assert row['action_shots']['p95'] == np.quantile(cost['action_shots'], .95)
        report[stage] = {'rows': count, 'episodes': episodes, 'collision_contacts': contacts, 'sha256': sha(DATA / f'{stage}.jsonl')}
    frozen = json.loads((DATA / 'frozen-selection.json').read_text())
    assert frozen['validation_sha256'] == report['validation']['sha256']
    assert frozen['manifest_sha256'] == sha(DATA / 'manifest.json')
    report['frozen_selection_matches'] = True
    report['mechanism_rows'] = len((DATA / 'mechanism.jsonl').read_text().splitlines())
    assert report['mechanism_rows'] == 135
    matched = [json.loads(s) for s in (DATA / 'matched.jsonl').read_text().splitlines()]
    paired = []
    for c in (.4, .25, .15):
        for budget in (128, 512, 2048):
            def scores(n):
                return {r['seed']: r['success_rate'] for r in matched
                        if r['clearance'] == c and r['allocation']['n_steps'] == n
                        and r['allocation']['shots'] == budget // n}
            a, b = scores(2), scores(8)
            differences = [a[s] - b[s] for s in range(5)]
            mean = float(np.mean(differences))
            half = float(2.776 * np.std(differences, ddof=1) / np.sqrt(5))
            paired.append({'clearance': c, 'budget': budget, 'n2_minus_n8': differences,
                           'mean': mean, 'paired_t_interval_95': [mean - half, mean + half]})
    (DATA / 'paired-integration.json').write_text(json.dumps(paired, indent=2) + '\n')
    (DATA / 'integrity-audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA, help='Experiment directory including full traces')
    DATA = parser.parse_args().data.resolve()
    audit()
