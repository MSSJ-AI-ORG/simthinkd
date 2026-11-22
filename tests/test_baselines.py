"""Tests for tools/baselines/baselines.py (fixed baselines, evaluation tool outside the engine).

    python -X utf8 -m pytest -q tests/test_baselines.py
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('sklearn')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'baselines'))
import baselines as B  # noqa: E402

CLASSES = ['a', 'b', 'c']


def toy(n_groups=12, per=5, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for g in range(n_groups):
        for j in range(per):
            y = CLASSES[(g + j) % 3]
            c = CLASSES.index(y)
            x = {'f1': float(c + rng.normal(0, 0.8)), 'f2': float(rng.normal(0, 1)),
                 'f3': None if (g + j) % 7 == 0 else float(-c + rng.normal(0, 0.8))}
            rows.append({'id': f'g{g}:{j}', 'x': x, 'y': y, 'group': f'v{g:02d}'})
    return rows


def oof_from_truth(rows, seeds, flip_every=0):
    out = {}
    for s in seeds:
        p = {}
        for i, r in enumerate(rows):
            c = r['y']
            if flip_every and i % flip_every == 0:
                c = CLASSES[(CLASSES.index(c) + 1) % 3]
            p[r['id']] = {'choice': c, 'conf': 0.9 if i % 2 else 0.6}
        out[str(s)] = p
    return out


SEEDS = [11, 12]


@pytest.fixture(scope='module')
def result():
    rows = toy()
    return B.run_baselines(rows, classes=CLASSES, seeds=SEEDS, n_boot=200,
                           others={'D': oof_from_truth(rows, SEEDS, flip_every=4)})


def test_same_input_same_output(result):
    rows = toy()
    again = B.run_baselines(rows, classes=CLASSES, seeds=SEEDS, n_boot=200,
                            others={'D': oof_from_truth(rows, SEEDS, flip_every=4)})
    assert B.dumps(again) == B.dumps(result)
    assert 'timing' not in result


def test_all_models_reported(result):
    for m in B.MODEL_ORDER:
        r = result['models'][m]
        if 'skipped' in r:
            assert m == 'LightGBM'
            continue
        assert set(r['per_seed']) == {str(s) for s in SEEDS}
        assert 0.0 <= r['acc_mean'] <= 1.0 and 0.0 <= r['ece_mean'] <= 1.0
        assert len(r['chosen_settings'][str(SEEDS[0])]) == 5
        for ch in r['chosen_settings'][str(SEEDS[0])]:
            assert ch['params'] in B.GRIDS[m]
    assert result['input']['feature_keys'] == ['f1', 'f2', 'f3']
    assert result['best_baseline_by_mean_accuracy'] in B.MODEL_ORDER


def test_other_model_metrics_and_pairs(result):
    d = result['others']['D']
    assert d['acc_mean'] == pytest.approx(1 - 15 / 60)  # every 4th of 60 rows flipped
    present = [m for m in B.MODEL_ORDER if 'skipped' not in result['models'][m]]
    for m in present:
        p = result['paired'][f'D - {m}']
        assert p['lo'] <= p['diff'] <= p['hi']
        assert p['diff'] == pytest.approx(d['acc_mean'] - result['models'][m]['acc_mean'])


def test_groups_never_split():
    groups = [f'v{i // 3}' for i in range(30)]
    for seed in (1, 2, 3):
        f = B.assign_folds(groups, seed, 5)
        for g in set(groups):
            assert len({int(f[i]) for i, x in enumerate(groups) if x == g}) == 1
        assert sorted(set(f.tolist())) == [0, 1, 2, 3, 4]


def test_fold_rule_matches_track_rule():
    groups = [f'v{i % 7}' for i in range(21)]
    uniq = sorted(set(groups))
    random.Random(20261126).shuffle(uniq)
    want = {g: i % 5 for i, g in enumerate(uniq)}
    assert B.assign_folds(groups, 20261126, 5).tolist() == [want[g] for g in groups]


def reference_boot(a, b, videos, n_boot, seed):
    """Copy of s7_improve/improve_lib.boot_video_diff (the rule used for s12 D - A)."""
    groups = {}
    for i, v in enumerate(videos):
        groups.setdefault(v, []).append(i)
    vids = sorted(groups)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = []
        for _ in vids:
            idx += groups[vids[rng.randrange(len(vids))]]
        diffs.append(sum(a[i] - b[i] for i in idx) / len(idx))
    diffs.sort()
    return {'diff': (sum(a) - sum(b)) / len(a), 'lo': diffs[int(0.025 * n_boot)],
            'hi': diffs[int(0.975 * n_boot) - 1]}


def test_bootstrap_matches_reference():
    rng = np.random.RandomState(3)
    a = rng.randint(0, 2, 40).tolist()
    b = rng.randint(0, 2, 40).tolist()
    vids = [f'v{i // 4}' for i in range(40)]
    got = B.boot_group_diff(a, b, vids, 500, 99)
    ref = reference_boot(a, b, vids, 500, 99)
    for k in ('diff', 'lo', 'hi'):
        assert got[k] == ref[k]


def test_metrics_known_values():
    truth = np.array([0, 0, 1, 1])
    choice = np.array([0, 1, 1, 1])
    conf = np.array([0.95, 0.55, 0.95, 0.65])
    m = B.metrics(choice, conf, truth, top_frac=0.5)
    assert m['acc'] == 0.75
    # bins: (0.5,0.6] one wrong at 0.55 -> 0.25*0.55 ; (0.6,0.7] one right at 0.65 -> 0.25*0.35 ;
    # (0.9,1.0] two right at 0.95 -> 0.5*0.05
    assert m['ece'] == pytest.approx(0.25 * 0.55 + 0.25 * 0.35 + 0.5 * 0.05)
    assert m['acc_top70'] == 1.0


def test_lightgbm_missing_is_marked(monkeypatch):
    monkeypatch.setattr(B, '_lightgbm', lambda: None)
    rows = toy(n_groups=10, per=4)
    r = B.run_baselines(rows, classes=CLASSES, seeds=[5], models=['LightGBM', 'LogisticRegression'], n_boot=50)
    assert r['models']['LightGBM'] == {'skipped': 'lightgbm not installed'}
    assert 'acc_mean' in r['models']['LogisticRegression']
    assert r['versions']['lightgbm'] is None


def test_extra_train_only_trains():
    rows = toy(n_groups=10, per=4)
    extra = [{'x': {'f1': float(i % 3), 'f2': 0.0}, 'y': CLASSES[i % 3]} for i in range(30)]
    r = B.run_baselines(rows, classes=CLASSES, seeds=[5], models=['LogisticRegression'], extra_train=extra,
                        n_boot=50)
    assert r['input']['n_rows'] == 40 and r['input']['n_extra_train'] == 30
    assert sum(r['input']['rows_by_class'].values()) == 40


def test_bad_input_refused():
    rows = toy(n_groups=6, per=3)
    with pytest.raises(ValueError):
        B.run_baselines(rows + [dict(rows[0])], classes=CLASSES, seeds=[1], models=['LogisticRegression'])
    with pytest.raises(ValueError):
        B.run_baselines(rows, classes=['a', 'b'], seeds=[1], models=['LogisticRegression'])
    others = {'D': oof_from_truth(rows, [1])}
    del others['D']['1'][rows[0]['id']]
    with pytest.raises(ValueError):
        B.run_baselines(rows, classes=CLASSES, seeds=[1], models=['LogisticRegression'], others=others)


def test_cli_roundtrip(tmp_path):
    rows = toy(n_groups=8, per=3)
    inp = tmp_path / 'in.json'
    inp.write_text(json.dumps({'rows': rows, 'classes': CLASSES, 'seeds': [7]}), encoding='utf8')
    out = tmp_path / 'out.json'
    assert B.main(['--input', str(inp), '--out', str(out), '--models', 'LogisticRegression', '--n-boot', '50']) == 0
    d = json.loads(out.read_text(encoding='utf8'))
    assert d['protocol']['fold_seeds'] == [7]
