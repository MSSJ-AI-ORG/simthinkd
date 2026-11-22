"""ForestHead and the hybrid decider (0.6.0.dev0, off by default). Run from the repository folder:

    PYTHONPATH=src python -X utf8 -m pytest -q tests/test_forest_head.py

1. Off by default: with simthinkd.forest_head imported, the 100 reference cases answer exactly as before
   (tests/.parity-data/numeric_reference.json, made by the unmodified code), and no existing module imports it.
2. OOB: each training row's probability is the mean over exactly the trees whose bootstrap sample left it out
   (recomputed by hand and checked against scikit-learn's own oob_decision_function_); on random labels the OOB
   probabilities do not memorise the rows while the whole forest does.
3. Save and load give the same answers; a changed forest file or a wrong recorded hash is refused.
4. fit_hybrid end to end: forest probabilities reach the decider as forest_p_<choice>, rows sharing a forest_id are
   one forest example, the saved folder reloads with the same answers, and a changed forest is refused.
"""
import json
import random
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('sklearn')

from simthinkd import Decider  # noqa: E402
from simthinkd import forest_head as fh  # noqa: E402
from simthinkd.forest_head import PREFIX, ForestHead, HybridDecider, fit_hybrid  # noqa: E402

HERE = Path(__file__).resolve().parent
TOL = 1e-6


def toy(n=160, seed=3, noise=False):
    rng = random.Random(seed)
    rows, labels = [], []
    for _ in range(n):
        a, b, c = rng.uniform(0, 4), rng.uniform(-2, 2), rng.uniform(0, 1)
        y = 'SLOW' if a > 2.5 else 'STOP' if b > 1.0 else 'PASS'
        if noise:
            y = rng.choice(['PASS', 'SLOW', 'STOP'])
        rows.append({'a': a, 'b': b, 'c': c})
        labels.append(y)
    return rows, labels


def test_off_by_default_matches_reference_cases():
    ref = json.loads((HERE / '.parity-data' / 'numeric_reference.json').read_text(encoding='utf8'))
    cases = ref['cases']
    assert len(cases) == 100
    for case in cases:
        got = Decider(case['preset']).decide(case['state'], recent_actions=case.get('recent') or None)
        assert got.choice == case['choice']
        assert abs(got.confidence - case['confidence']) < TOL
        assert all(abs(got.probabilities[k] - v) < TOL for k, v in case['probabilities'].items())
    src = Path(fh.__file__).resolve().parent
    for module in src.glob('*.py'):
        if module.name != 'forest_head.py':
            assert 'forest_head' not in module.read_text(encoding='utf8'), f'{module.name} must not use the forest'


def test_oob_uses_only_trees_that_did_not_see_the_row():
    from sklearn.ensemble import RandomForestClassifier
    rows, labels = toy()
    head = ForestHead(['PASS', 'SLOW', 'STOP'], ['a', 'b', 'c'], params={'min_samples_leaf': 1}, seed=11,
                      n_estimators=60)
    oob = head.fit(rows, labels)
    X = head.matrix(rows)
    n = len(rows)
    for i in range(n):
        unseen = [t for t, s in zip(head.model.estimators_, head.model.estimators_samples_) if i not in set(s)]
        assert len(unseen) == head.oob_counts[i]
        assert unseen, 'with 60 trees every row is left out by some tree'
        by_hand = np.mean([t.predict_proba(X[i:i + 1])[0] for t in unseen], axis=0)
        assert np.allclose(oob[i], by_hand, atol=1e-12)
    ref = RandomForestClassifier(n_estimators=60, random_state=11, n_jobs=1, min_samples_leaf=1, oob_score=True)
    ref.fit(X, head._labels(labels))
    assert np.allclose(oob, ref.oob_decision_function_, atol=1e-12)
    assert np.allclose(head.predict_proba(rows), ref.predict_proba(X), atol=1e-12)


def test_oob_does_not_memorise_random_labels():
    rows, labels = toy(n=300, seed=5, noise=True)
    head = ForestHead(['PASS', 'SLOW', 'STOP'], ['a', 'b', 'c'], seed=2, n_estimators=200)
    oob = head.fit(rows, labels)
    y = head._labels(labels)
    full_acc = float((head.predict_proba(rows).argmax(1) == y).mean())
    oob_acc = float((oob.argmax(1) == y).mean())
    assert full_acc > 0.9, full_acc          # the whole forest has seen these rows
    assert oob_acc < 0.5, oob_acc            # chance is 1/3: OOB knows nothing about a random label


def test_unseen_choice_gets_zero_and_bad_input_is_refused():
    rows, labels = toy()
    head = ForestHead(['PASS', 'SLOW', 'STOP', 'NEVER'], ['a', 'b', 'c'], seed=1, n_estimators=30)
    oob = head.fit(rows, labels)
    assert oob.shape == (len(rows), 4) and np.all(oob[:, 3] == 0)
    assert np.allclose(oob.sum(1), 1.0)
    p = head.predict_proba([{'a': 3.0, 'b': 0.0, 'c': 0.5}])
    assert p.shape == (1, 4) and p[0, 3] == 0 and p[0].argmax() == 1
    with pytest.raises(ValueError):
        head.predict_proba([{'a': 1.0, 'b': 0.0}])
    with pytest.raises(ValueError):
        head.predict_proba([{'a': float('nan'), 'b': 0.0, 'c': 0.0}])
    with pytest.raises(ValueError):
        head.fit(rows, ['OTHER'] * len(rows))
    with pytest.raises(ValueError):
        ForestHead(['A'], ['x'], params={'n_estimators': 5})


def test_save_load_same_answers_and_hash_check(tmp_path):
    rows, labels = toy()
    head = ForestHead(['PASS', 'SLOW', 'STOP'], ['a', 'b', 'c'], params={'max_depth': 6}, seed=4, n_estimators=40)
    head.fit(rows, labels)
    folder = head.save(tmp_path / 'forest')
    card = json.loads((folder / 'forest.json').read_text(encoding='utf8'))
    assert card['sha256'] == fh._sha(folder / 'forest.pkl') == head.sha256
    probe = toy(n=50, seed=9)[0]
    again = ForestHead.load(folder)
    assert np.array_equal(again.predict_proba(probe), head.predict_proba(probe))
    assert again.inputs == head.inputs and again.choices == head.choices and again.params == head.params
    with open(folder / 'forest.pkl', 'ab') as stream:   # a changed file (pickle ignores the trailing byte)
        stream.write(b'\x00')
    with pytest.raises(RuntimeError):
        ForestHead.load(folder)
    loose = ForestHead.load(folder, check_sha256=False)
    assert np.array_equal(loose.predict_proba(probe), head.predict_proba(probe))
    head.save(folder)
    card = json.loads((folder / 'forest.json').read_text(encoding='utf8'))
    card['sha256'] = '0' * 64
    (folder / 'forest.json').write_text(json.dumps(card), encoding='utf8')
    with pytest.raises(RuntimeError):
        ForestHead.load(folder)


def belt_rows(n=260, seed=7, repeat=2):
    """Belt toy: the sentence says little, the numbers decide. Each train shot is repeated `repeat` times under
    one forest_id (as a weighted real shot is)."""
    from simthinkd import build_request
    actions = {'PASS': 'Let the part continue.', 'SLOW_BELT': 'Slow the belt.', 'STOP': 'Stop the line.'}
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        speed, heat = rng.uniform(0, 4), rng.uniform(0, 1)
        action = 'STOP' if heat > 0.8 else 'SLOW_BELT' if speed > 2.5 else 'PASS'
        split = 'validation' if i % 10 == 0 else 'calibration' if i % 10 == 1 else 'train'
        body = build_request(f'part on belt | surface {rng.choice(["clean", "dusty"])}', actions, 'Keep it safe.',
                             measures={'speed': speed, 'heat': heat})
        for j in range(repeat if split == 'train' else 1):
            rows.append({'id': f'shot{i}#r{j}', 'split': split, 'request': body,
                         'expected': {'operation': action}, **({'forest_id': f'shot{i}'} if split == 'train' else {})})
    return rows, actions


def test_fit_hybrid_end_to_end(tmp_path):
    pytest.importorskip('torch')
    rows, actions = belt_rows()
    card = {'name': 'belt-hybrid', 'actions': actions, 'goal': 'Keep it safe.', 'url': 'sim://custom', 'title': '',
            'model': 'simthinkd'}
    out = tmp_path / 'hybrid'
    hd = fit_hybrid(rows, out, forest_params={'min_samples_leaf': 2}, forest_seed=5, n_estimators=80, steps=200,
                    card=card, quiet=True)
    dcard = json.loads((out / 'decider.json').read_text(encoding='utf8'))
    n_train_shots = len({r['forest_id'] for r in rows if 'forest_id' in r})
    assert dcard['hybrid']['forest_rows'] == n_train_shots
    assert dcard['hybrid']['inputs'] == ['heat', 'speed']
    assert dcard['hybrid']['forest_sha256'] == hd.forest.sha256
    names = [PREFIX + c for c in actions]
    assert set(names) <= set(dcard['measures']['names'])
    assert isinstance(hd, HybridDecider) and set(hd.measure_names) == {'heat', 'speed', *names}
    stop = hd.decide('part on belt | surface clean', measures={'speed': 1.0, 'heat': 0.95})
    slow = hd.decide('part on belt | surface clean', measures={'speed': 3.6, 'heat': 0.2})
    calm = hd.decide('part on belt | surface clean', measures={'speed': 0.4, 'heat': 0.1})
    assert (stop.choice, slow.choice, calm.choice) == ('STOP', 'SLOW_BELT', 'PASS')
    again = HybridDecider(str(out))
    plain = Decider(str(out))   # the same folder as a plain decider, fed the forest measures by hand
    for m in [{'speed': s / 10, 'heat': h / 10} for s in range(0, 40, 7) for h in range(0, 10, 3)]:
        a = hd.decide('part on belt | surface dusty', measures=m)
        b = again.decide('part on belt | surface dusty', measures=m)
        c = plain.decide('part on belt | surface dusty', measures=hd.forest_measures(m))
        for other in (b, c):
            assert a.choice == other.choice
            assert all(abs(a.probabilities[k] - other.probabilities[k]) < TOL for k in a.probabilities)
    body = again.request('part on belt | surface clean', measures={'speed': 3.6, 'heat': 0.2})
    assert again.predict(body)['operation']['choice'] == 'SLOW_BELT'   # request already carries the forest measures
    with pytest.raises(ValueError):
        again.decide('part on belt | surface clean')          # the forest needs the numbers
    with open(out / 'forest' / 'forest.pkl', 'ab') as stream:
        stream.write(b'\x00')
    with pytest.raises(RuntimeError):
        HybridDecider(str(out))


def test_fit_hybrid_refuses_bad_rows(tmp_path):
    rows, _ = belt_rows(n=40, repeat=2)
    clash = json.loads(json.dumps(rows))
    clash[0]['request']['state']['measures'][PREFIX + 'PASS'] = 0.5
    with pytest.raises(ValueError):
        fit_hybrid(clash, tmp_path / 'a', steps=10, quiet=True)
    differ = json.loads(json.dumps(rows))
    twin = [r for r in differ if r.get('forest_id') == differ[2]['forest_id']]
    twin[1]['expected']['operation'] = 'STOP' if twin[0]['expected']['operation'] != 'STOP' else 'PASS'
    with pytest.raises(ValueError):
        fit_hybrid(differ, tmp_path / 'b', steps=10, quiet=True)
    with pytest.raises(ValueError):
        HybridDecider(str(_plain_folder(tmp_path / 'plain')))


def _plain_folder(folder):
    """A decider folder without a forest (a copy of a preset's weights)."""
    from simthinkd.core import PRESETS, WEIGHTS
    info = PRESETS['doom-defend']
    folder.mkdir(parents=True)
    (folder / 'weights.npz').write_bytes((WEIGHTS / info['weights']).read_bytes())
    card = {'name': 'plain', 'actions': info['actions'], 'goal': info['goal'], 'weights': 'weights.npz'}
    (folder / 'decider.json').write_text(json.dumps(card), encoding='utf8')
    return folder


def test_fit_hybrid_forest_equals_plain_forest_on_the_same_rows(tmp_path):
    pytest.importorskip('torch')
    from sklearn.ensemble import RandomForestClassifier
    rows, actions = belt_rows(n=120, repeat=3)
    hd = fit_hybrid(rows, tmp_path / 'h', forest_params={'max_depth': 5}, forest_seed=9, n_estimators=50, steps=20,
                    quiet=True)
    first = {}
    for r in rows:
        if 'forest_id' in r:
            first.setdefault(r['forest_id'], r)
    X = hd.forest.matrix([r['request']['state']['measures'] for r in first.values()])
    y = hd.forest._labels([r['expected']['operation'] for r in first.values()])
    plain = RandomForestClassifier(n_estimators=50, random_state=9, n_jobs=1, max_depth=5).fit(X, y)
    probe = [{'speed': s / 7, 'heat': h / 9} for s in range(28) for h in range(9)]
    assert np.array_equal(hd.forest.predict_proba(probe), hd.forest._expand(plain.predict_proba(hd.forest.matrix(probe))))
