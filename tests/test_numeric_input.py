"""Numeric input (measures) tests for the numfork copy. Run from the folder:

    .venv\\Scripts\\python.exe -X utf8 -m pytest -q tests\\test_numeric_input.py

1. Requests WITHOUT measures give the same decisions and probabilities as the original unmodified simthinkd
   (reference cases were produced by the original code: tests/.parity-data/numeric_reference.json).
2. A decider whose weights are padded with zero columns for the measure block, and whose decider.json carries a
   measure spec, gives the same answers when no measures are sent (zero-filled block = no change).
3. Measure features: standardized value and quintile level move monotonically with the number; a missing
   measure is zeros; each choice slot gets its own copy of the block; bad input is refused.
4. A decider trained with measures saves and reloads with identical outputs.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from simthinkd import Decider, build_request
from simthinkd.core import PRESETS, WEIGHTS
from simthinkd.policy import LEVELS, SLOTS, Policy, encode, measure_features

HERE = Path(__file__).resolve().parent
REFERENCE = json.loads((HERE / '.parity-data' / 'numeric_reference.json').read_text(encoding='utf8'))
TOL = 1e-6


def spec_for(names):
    k = len(names)
    return {'names': list(names), 'mean': [0.] * k, 'std': [1.] * k,
            'cuts': [[-1., 0., 1., 2.] for _ in names], 'levels': LEVELS}


def padded_folder(tmp, preset, names):
    """The preset's weights with zero columns appended for the measure block, plus a decider.json with the spec."""
    info = PRESETS[preset]
    saved = dict(np.load(WEIGHTS / info['weights'], allow_pickle=False))
    extra = SLOTS * LEVELS_PLUS_Z * len(names)
    saved['local.weight'] = np.concatenate(
        [saved['local.weight'], np.zeros((saved['local.weight'].shape[0], extra), np.float32)], axis=1)
    folder = Path(tmp)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / 'weights.npz', **saved)
    card = {'name': preset + '-padded', 'actions': info['actions'], 'goal': info['goal'], 'url': info['url'],
            'title': info['title'], 'model': info['model'], 'weights': 'weights.npz',
            'measures': spec_for(names)}
    (folder / 'decider.json').write_text(json.dumps(card), encoding='utf8')
    return folder


LEVELS_PLUS_Z = 1 + LEVELS  # per measure: one standardized value + five level flags


def same(a, b):
    assert a['choice'] == b.choice
    assert abs(a['confidence'] - b.confidence) < TOL
    for key, value in a['probabilities'].items():
        assert abs(value - b.probabilities[key]) < TOL


def test_without_measures_matches_original_code():
    for case in REFERENCE['cases']:
        decider = Decider(case['preset'])
        recent = case.get('recent') or None
        same(case, decider.decide(case['state'], recent_actions=recent))


def test_padded_decider_with_spec_matches_when_measures_absent(tmp_path):
    for preset in PRESETS:
        folder = padded_folder(tmp_path / preset, preset, ['speed', 'count'])
        padded = Decider(str(folder))
        assert padded.measure_names == ['speed', 'count']
        for case in REFERENCE['cases']:
            if case['preset'] != preset:
                continue
            same(case, padded.decide(case['state'], recent_actions=case.get('recent') or None))


def test_spec_features_monotone_and_levels():
    spec = {'names': ['speed'], 'mean': [2.], 'std': [1.], 'cuts': [[1., 2., 3., 4.]], 'levels': LEVELS}
    values = np.arange(0, 6.01, 0.25)
    feats = np.stack([measure_features(spec, {'speed': v}) for v in values])
    z, levels = feats[:, 0], feats[:, 1:]
    assert np.all(np.diff(z) > 0), 'standardized value must rise with the number'
    level_index = levels.argmax(1)
    assert np.all(levels.sum(1) == 1), 'exactly one level is on'
    assert np.all(np.diff(level_index) >= 0), 'quintile level must not fall as the number rises'
    assert level_index[0] == 0 and level_index[-1] == LEVELS - 1


def test_missing_measure_is_zero_and_slot_block_placement():
    spec = spec_for(['speed', 'count'])
    assert not np.any(measure_features(spec, None))
    assert not np.any(measure_features(spec, {}))
    offered = {'PASS': 'Pass.', 'REJECT': 'Reject.'}
    body = build_request('part on the belt', offered, 'Ship good parts.', measures={'speed': 0.5})
    x, groups, rows, ops = encode(body, spec)
    base, _, _, _ = encode(build_request('part on the belt', offered, 'Ship good parts.'), None)
    assert x.shape[1] == base.shape[1] + SLOTS * LEVELS_PLUS_Z * 2
    block = x[:, base.shape[1]:].reshape(len(rows), SLOTS, -1)
    for i, g in enumerate(groups):
        assert np.count_nonzero(block[i, g]) > 0
        assert not np.any(np.delete(block[i], g, axis=0)), 'a row uses only its own choice slot'
    assert np.allclose(x[:, :base.shape[1]], base), 'the text features are untouched'


def test_bad_measure_input_is_refused():
    spec = spec_for(['speed'])
    with pytest.raises(ValueError):
        measure_features(spec, {'unknown': 1.})
    with pytest.raises(ValueError):
        measure_features(spec, {'speed': float('nan')})
    with pytest.raises(ValueError):
        build_request('x', {'A': 'a'}, 'g', measures={})
    plain = Decider('doom-defend')
    with pytest.raises(ValueError):
        plain.decide('seen: Demon left a30 d5 | enemies 1 | sway left | gun ready | ammo25', measures={'speed': 1.})


def test_policy_refuses_width_mismatch(tmp_path):
    folder = padded_folder(tmp_path / 'bad', 'doom-defend', ['speed'])
    card = json.loads((folder / 'decider.json').read_text(encoding='utf8'))
    card.pop('measures')
    (folder / 'decider.json').write_text(json.dumps(card), encoding='utf8')
    broken = Decider(str(folder))  # weights expect the measure block but the spec is gone
    with pytest.raises(ValueError):
        broken.decide('seen: Demon left a30 d5 | enemies 1 | sway left | gun ready | ammo25')


def test_trained_with_measures_saves_and_reloads(tmp_path):
    pytest.importorskip('torch')
    import random
    import simthinkd
    rng = random.Random(7)
    items = []
    for _ in range(240):
        speed = rng.uniform(0, 4)
        action = 'SLOW_BELT' if speed > 2.5 else 'PASS'
        items.append({'state': f'part on belt | surface {rng.choice(["clean", "dusty"])}', 'action': action,
                      'measures': {'speed': speed, 'count': rng.uniform(0, 9)}})
    actions = {'PASS': 'Let the part continue.', 'SLOW_BELT': 'Slow the belt.'}
    out = tmp_path / 'measured'
    fitted = simthinkd.fit(items, actions, goal='Keep the line moving.', out=out, steps=200, quiet=True)
    card = json.loads((out / 'decider.json').read_text(encoding='utf8'))
    assert card['measures']['names'] == ['count', 'speed']
    reloaded = Decider(str(out))
    assert reloaded.measure_names == ['count', 'speed']
    slow = fitted.decide('part on belt | surface clean', measures={'speed': 3.8, 'count': 1.})
    fast = fitted.decide('part on belt | surface clean', measures={'speed': 0.2, 'count': 1.})
    assert slow.choice == 'SLOW_BELT' and fast.choice == 'PASS', 'the learned measure must change the decision'
    probe = [({'speed': 0.5, 'count': 2.}), ({'speed': 3.5, 'count': 8.}), None]
    for m in probe:
        a = fitted.decide('part on belt | surface clean', measures=m)
        b = reloaded.decide('part on belt | surface clean', measures=m)
        assert a.choice == b.choice
        assert all(abs(a.probabilities[k] - b.probabilities[k]) < TOL for k in a.probabilities)
    assert reloaded.sha256 == fitted.sha256
