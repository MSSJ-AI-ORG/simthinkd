# -*- coding: utf-8 -*-
"""Fixed baselines for SimThink D records (evaluation tool, outside the engine).

Given rows (feature dict, true label, group key), this runs the same group-wise k-fold cross-validation over
several fold seeds for four general models, each tuned on a small grid by an inner group split of the outer
training part only:

    RandomForest, LightGBM (skipped and marked when not installed), HistGradientBoosting, LogisticRegression

and reports, per model: accuracy, ECE (10 equal-width bins), accuracy of the 70 % most confident rows, per seed
and averaged. Out-of-fold predictions of other models (for example SimThink D) can be passed in; every other
model is compared with every baseline (and with the other given models) by a paired bootstrap that resamples
whole groups. The output is one JSON-ready dict.

Deterministic: fixed seeds, single-thread model fits, sorted keys. The same input gives the same output
(timings are only included with record_time=True and are kept under one key, 'timing').

Fold rule (same as the s7/s12 tracks): the sorted unique group keys are shuffled with random.Random(seed),
the i-th group goes to fold i % n_folds. Bootstrap rule (same as improve_lib.boot_video_diff): groups sorted,
random.Random(boot_seed), n_boot draws of len(groups) groups with replacement, 2.5 / 97.5 % order statistics.

Library use:
    from baselines import run_baselines
    res = run_baselines(rows, classes=[...], seeds=[...], others={'D': {seed: {row_id: {'choice': c, 'conf': p}}}})

Command line:
    python -X utf8 tools/baselines/baselines.py --input rows.json --out result.json

    rows.json = {"rows": [{"id": .., "x": {..}, "y": .., "group": ..}, ..],
                 "classes": [..] (optional), "extra_train": [{"x": .., "y": ..}, ..] (optional),
                 "others": {"name": {"<seed>": {"<id>": {"choice": .., "conf": ..}}}} (optional),
                 "seeds": [..] (optional)}
"""
import argparse
import hashlib
import itertools
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

TOOL_VERSION = '0.1.0'
DEFAULT_SEEDS = (20261126, 20261127, 20261128)
DEFAULT_BOOT_SEED = 20261133
TOP_FRAC = 0.7
ECE_BINS = 10

# Small grids. Order matters: on equal inner accuracy the first setting wins.
GRIDS = {
    'RandomForest': [{'max_depth': d, 'min_samples_leaf': m} for d, m in itertools.product([None, 6], [1, 3])],
    'LightGBM': [{'num_leaves': n, 'learning_rate': lr} for n, lr in itertools.product([7, 15], [0.05, 0.1])],
    'HistGradientBoosting': [{'max_leaf_nodes': n, 'learning_rate': lr}
                             for n, lr in itertools.product([7, 15], [0.05, 0.1])],
    'LogisticRegression': [{'C': c} for c in (0.1, 1.0, 10.0)],
}
MODEL_ORDER = ['RandomForest', 'LightGBM', 'HistGradientBoosting', 'LogisticRegression']


def _lightgbm():
    try:
        import lightgbm  # noqa: F401
        return lightgbm
    except ImportError:
        return None


def make_model(name, params, seed):
    """Return an unfitted model. All are single-threaded and seeded."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == 'RandomForest':
        return make_pipeline(SimpleImputer(strategy='median'),
                             RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1, **params))
    if name == 'HistGradientBoosting':
        return HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=seed, **params)
    if name == 'LogisticRegression':
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(max_iter=5000, **params))
    if name == 'LightGBM':
        lgb = _lightgbm()
        return lgb.LGBMClassifier(n_estimators=200, min_child_samples=10, random_state=seed, n_jobs=1,
                                  deterministic=True, force_row_wise=True, verbose=-1, **params)
    raise ValueError(name)


# ---------------------------------------------------------------- input

def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
                          .encode('utf8')).hexdigest()


def check_rows(rows, classes):
    if not rows:
        raise ValueError('no rows')
    ids = [str(r.get('id', i)) for i, r in enumerate(rows)]
    if len(set(ids)) != len(ids):
        raise ValueError('row ids are not unique')
    for r in rows:
        for k in ('x', 'y', 'group'):
            if k not in r:
                raise ValueError(f'row without {k!r}: {r}')
        if r['y'] not in classes:
            raise ValueError(f'label {r["y"]!r} not in classes')
    return ids


def feature_keys_of(rows, extra):
    keys = set()
    for r in list(rows) + list(extra):
        keys.update(r['x'].keys())
    return sorted(keys)


def xmat(rows, keys):
    X = np.full((len(rows), len(keys)), np.nan)
    for i, r in enumerate(rows):
        for j, k in enumerate(keys):
            v = r['x'].get(k)
            if v is not None:
                X[i, j] = float(v)
    return X


def assign_folds(groups, seed, n_folds):
    """group key per row -> fold per row (same rule as improve_lib.assign_folds)."""
    uniq = sorted(set(groups))
    random.Random(seed).shuffle(uniq)
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    return np.asarray([fold_of[g] for g in groups], int)


# ---------------------------------------------------------------- metrics

def metrics(choice, conf, truth, top_frac=TOP_FRAC):
    choice, conf, truth = np.asarray(choice), np.asarray(conf, float), np.asarray(truth)
    correct = (choice == truth).astype(float)
    edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    n_top = int(round(top_frac * len(conf)))
    order = np.argsort(-conf, kind='stable')
    return {'acc': float(correct.mean()), 'ece': float(ece),
            'acc_top70': float(correct[order[:n_top]].mean()) if n_top else None}


def boot_group_diff(a, b, groups, n_boot, seed):
    """Paired bootstrap over whole groups (same draws as improve_lib.boot_video_diff). a, b = per-row scores."""
    idx_of = {}
    for i, g in enumerate(groups):
        idx_of.setdefault(g, []).append(i)
    keys = sorted(idx_of)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = []
        for _ in keys:
            idx += idx_of[keys[rng.randrange(len(keys))]]
        diffs.append(sum(a[i] - b[i] for i in idx) / len(idx))
    diffs.sort()
    return {'diff': float((sum(a) - sum(b)) / len(a)), 'lo': float(diffs[int(0.025 * n_boot)]),
            'hi': float(diffs[int(0.975 * n_boot) - 1]), 'n_boot': n_boot, 'boot_seed': seed}


# ---------------------------------------------------------------- fitting

def _proba_full(model, X, n_cls):
    P = model.predict_proba(X)
    full = np.zeros((len(X), n_cls))
    full[:, np.asarray(model.classes_, int)] = P
    return full


def _inner_select(name, X, y, groups, is_real, Xe, ye, seed, inner_folds):
    """Pick a grid setting by inner group k-fold on the outer training part. Extra rows only ever train."""
    grid = GRIDS[name]
    real_idx = np.flatnonzero(is_real)
    folds = assign_folds([groups[i] for i in real_idx], seed, inner_folds)
    scores = []
    for params in grid:
        hit, n = 0, 0
        for k in range(inner_folds):
            te = real_idx[folds == k]
            tn = real_idx[folds != k]
            if len(te) == 0 or len(tn) == 0:
                continue
            Xtr, ytr = X[tn], y[tn]
            if Xe is not None:
                Xtr, ytr = np.vstack([Xtr, Xe]), np.concatenate([ytr, ye])
            m = make_model(name, params, seed)
            m.fit(Xtr, ytr)
            hit += int((m.predict(X[te]) == y[te]).sum())
            n += len(te)
        scores.append(hit / n if n else 0.0)
    best = int(np.argmax(scores))  # first maximum
    return grid[best], scores


def _single_thread():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    except ImportError:  # pragma: no cover
        import contextlib
        return contextlib.nullcontext()


def run_baselines(rows, *, classes=None, seeds=DEFAULT_SEEDS, n_folds=5, inner_folds=3, extra_train=None,
                  others=None, models=None, n_boot=2000, boot_seed=DEFAULT_BOOT_SEED, top_frac=TOP_FRAC,
                  record_time=False, log=None):
    """Run the fixed baselines. Returns a JSON-ready dict.

    rows: [{'id', 'x': {feature: number|None}, 'y': label, 'group': key}] (id optional = position)
    extra_train: [{'x', 'y'}] rows added to every training part (never tested, never used for inner scoring)
    others: {name: {seed: {row_id: {'choice': label, 'conf': float}}}} out-of-fold predictions of other models
    """
    extra_train = list(extra_train or [])
    if classes is None:
        classes = sorted({r['y'] for r in rows} | {r['y'] for r in extra_train}, key=str)
    classes = list(classes)
    ids = check_rows(rows, classes)
    for r in extra_train:
        if r['y'] not in classes:
            raise ValueError(f'extra_train label {r["y"]!r} not in classes')
    seeds = [int(s) for s in seeds]
    models = list(models or MODEL_ORDER)
    keys = feature_keys_of(rows, extra_train)
    cidx = {c: i for i, c in enumerate(classes)}
    X = xmat(rows, keys)
    y = np.asarray([cidx[r['y']] for r in rows], int)
    groups = [str(r['group']) for r in rows]
    Xe = xmat(extra_train, keys) if extra_train else None
    ye = np.asarray([cidx[r['y']] for r in extra_train], int) if extra_train else None
    is_real = np.ones(len(rows), bool)
    say = log or (lambda *_: None)

    import sklearn
    lgb = _lightgbm()
    res = {
        'tool': 'simthinkd tools/baselines', 'tool_version': TOOL_VERSION,
        'input': {'n_rows': len(rows), 'n_groups': len(set(groups)), 'n_extra_train': len(extra_train),
                  'classes': classes, 'feature_keys': keys,
                  'rows_by_class': {c: int((y == i).sum()) for c, i in cidx.items()},
                  'rows_sha256': canonical_sha(rows), 'extra_train_sha256': canonical_sha(extra_train)},
        'protocol': {'fold_seeds': seeds, 'n_folds': n_folds, 'inner_folds': inner_folds,
                     'fold_rule': 'sorted groups shuffled by random.Random(seed); group i -> fold i % n_folds',
                     'inner_rule': 'same rule with the same seed on the outer training groups; choose the grid '
                                   'setting with the highest inner accuracy (first on ties); refit on all of the '
                                   'outer training part',
                     'grids': {m: GRIDS[m] for m in models}, 'top_frac': top_frac, 'ece_bins': ECE_BINS,
                     'bootstrap': {'n_boot': n_boot, 'boot_seed': boot_seed,
                                   'rule': 'paired; whole groups resampled; per-row score = correct averaged '
                                           'over fold seeds; 95 % percentile interval'}},
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__,
                     'lightgbm': getattr(lgb, '__version__', None)},
        'models': {}, 'others': {}, 'paired': {},
    }
    timing = {}
    corr = {}  # name -> per-row correct averaged over seeds
    with _single_thread():
        for name in models:
            if name == 'LightGBM' and lgb is None:
                res['models'][name] = {'skipped': 'lightgbm not installed'}
                say(name, 'skipped (lightgbm not installed)')
                continue
            t0 = time.perf_counter()
            per_seed, chosen, correct_runs = {}, {}, []
            for seed in seeds:
                folds = assign_folds(groups, seed, n_folds)
                choice = np.zeros(len(rows), int)
                conf = np.zeros(len(rows))
                chosen[str(seed)] = []
                for k in range(n_folds):
                    te = np.flatnonzero(folds == k)
                    tn = np.flatnonzero(folds != k)
                    params, inner = _inner_select(name, X[tn], y[tn], [groups[i] for i in tn], is_real[tn],
                                                  Xe, ye, seed, inner_folds)
                    Xtr, ytr = X[tn], y[tn]
                    if Xe is not None:
                        Xtr, ytr = np.vstack([Xtr, Xe]), np.concatenate([ytr, ye])
                    m = make_model(name, params, seed)
                    m.fit(Xtr, ytr)
                    P = _proba_full(m, X[te], len(classes))
                    choice[te] = P.argmax(axis=1)
                    conf[te] = P.max(axis=1)
                    chosen[str(seed)].append({'fold': k, 'params': params,
                                              'inner_acc': [round(s, 6) for s in inner]})
                per_seed[str(seed)] = metrics(choice, conf, y, top_frac)
                correct_runs.append((choice == y).astype(float))
            corr[name] = np.mean(np.vstack(correct_runs), axis=0)
            res['models'][name] = _summary(per_seed, corr[name], y, classes)
            res['models'][name]['chosen_settings'] = chosen
            timing[name] = round(time.perf_counter() - t0, 2)
            say(name, 'acc', round(res['models'][name]['acc_mean'], 4), 'ece',
                round(res['models'][name]['ece_mean'], 4), f'{timing[name]} s')

    for oname, by_seed in sorted((others or {}).items()):
        per_seed, correct_runs = {}, []
        for seed in sorted(by_seed, key=str):
            pred = by_seed[seed]
            missing = [i for i in ids if i not in pred]
            if missing:
                raise ValueError(f'{oname} seed {seed}: no prediction for {len(missing)} rows, e.g. {missing[:3]}')
            choice = np.asarray([cidx[pred[i]['choice']] for i in ids], int)
            conf = np.asarray([float(pred[i]['conf']) for i in ids])
            per_seed[str(seed)] = metrics(choice, conf, y, top_frac)
            correct_runs.append((choice == y).astype(float))
        corr[oname] = np.mean(np.vstack(correct_runs), axis=0)
        res['others'][oname] = _summary(per_seed, corr[oname], y, classes)

    base_names = [m for m in models if m in corr]
    other_names = list((others or {}).keys())  # pairs among others follow the given order: first - later
    for i, o in enumerate(other_names):
        for b in base_names + other_names[i + 1:]:
            res['paired'][f'{o} - {b}'] = boot_group_diff(list(corr[o]), list(corr[b]), groups, n_boot, boot_seed)
    if base_names:
        best = max(base_names, key=lambda m: (res['models'][m]['acc_mean'], -base_names.index(m)))
        res['best_baseline_by_mean_accuracy'] = best
    if record_time:
        res['timing'] = {'wall_s_per_model': timing}
    return res


def _summary(per_seed, corr_mean, y, classes):
    accs = [v['acc'] for v in per_seed.values()]
    out = {'per_seed': per_seed,
           'acc_mean': float(np.mean(accs)),
           'acc_sd_over_seeds': float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
           'ece_mean': float(np.mean([v['ece'] for v in per_seed.values()])),
           'acc_top70_mean': float(np.mean([v['acc_top70'] for v in per_seed.values()])),
           'acc_by_class_mean_over_seeds': {c: (float(corr_mean[y == i].mean()) if (y == i).any() else None)
                                            for i, c in enumerate(classes)}}
    return out


def _clean(o):
    """Make the dict JSON-safe (NaN -> None)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, np.generic):
        return _clean(o.item())
    return o


def dumps(res):
    return json.dumps(_clean(res), ensure_ascii=False, indent=1, sort_keys=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--input', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, nargs='*')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--boot-seed', type=int, default=DEFAULT_BOOT_SEED)
    ap.add_argument('--models', nargs='*')
    ap.add_argument('--time', action='store_true', help='add wall times (output is then not byte-identical)')
    a = ap.parse_args(argv)
    d = json.loads(Path(a.input).read_text(encoding='utf8'))
    res = run_baselines(d['rows'], classes=d.get('classes'), seeds=a.seeds or d.get('seeds') or DEFAULT_SEEDS,
                        extra_train=d.get('extra_train'), others=d.get('others'), models=a.models,
                        n_boot=a.n_boot, boot_seed=a.boot_seed, record_time=a.time,
                        log=lambda *s: print(*s, flush=True))
    Path(a.out).write_text(dumps(res), encoding='utf8')
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
