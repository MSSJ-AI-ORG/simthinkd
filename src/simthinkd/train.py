"""Train a decider from your own examples. Needs PyTorch (`pip install "simthinkd[train]"`); inference needs only NumPy.

    import simthinkd
    d = simthinkd.fit(examples, actions, goal="Ship only good parts.", out="my_decider")
    d.decide("part: defect dent | severity severe | image clear")

`examples` is a list of (situation sentence, action name) pairs, usually written by a rule teacher running in your
simulator. The model is a randomly initialised small ranker (no pretrained weights), trained with sampled residual
rewards against a proper scoring rule (Brier); the checkpoint with the lowest validation Brier is kept and its
temperature is fitted on a separate calibration split. Splits are made by a hash of each example's id.

Command line (folder of train/validation/calibration .jsonl.gz rows, see docs/TRAINING.md):
    simthinkd train --data data/toy --out models/toy --steps 600
"""
import copy
import gzip
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .core import Decider, build_request
from .policy import encode

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def _torch():
    try:
        import torch
    except ImportError as error:
        raise ImportError('training needs PyTorch: pip install "simthinkd[train]"') from error
    return torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_for(name):
    digit = int(hashlib.sha256(name.encode()).hexdigest(), 16) % 10
    return 'validation' if digit == 0 else 'calibration' if digit == 1 else 'train'


def _ranker(torch, width):
    class Ranker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.local = torch.nn.Linear(width, 128)
            self.context = torch.nn.Linear(128 * 3, 96)
            self.score = torch.nn.Linear(96, 1)

        def forward(self, x, mask):
            h = torch.relu(self.local(x))
            mean = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            maximum = h.masked_fill(~mask[..., None], -1e9).max(1).values
            c = torch.cat([mean, maximum], -1)[:, None].expand(-1, h.shape[1], -1)
            return self.score(torch.relu(self.context(torch.cat([h, c], -1)))).squeeze(-1)
    return Ranker()


def _probabilities(torch, scores, groups, mask, temperature=1.):
    scores = scores / temperature
    slots = 9 if groups.shape[1] > 8 and (groups == 8).any() else 8
    membership = (groups[..., None] == torch.arange(slots, device=scores.device)) & mask[..., None]
    count = membership.sum(1)
    expanded = scores[..., None].masked_fill(~membership, -1e9)
    denom = torch.logsumexp(expanded, 1)
    op_logits = (denom - count.clamp_min(1).log()).masked_fill(count == 0, -1e9)
    op = torch.softmax(op_logits, -1)
    conditional = torch.exp(expanded - denom[:, None]) * membership
    return (conditional * op[:, None]).sum(-1), op


def measure_spec(rows):
    """Measure spec from the training rows: names seen in their requests; per name the mean and standard deviation
    (std 1 when constant) and the four quintile cut points. Written into decider.json as "measures"."""
    values = {}
    for row in rows:
        for name, value in (row['request']['state'].get('measures') or {}).items():
            values.setdefault(name, []).append(float(value))
    if not values:
        return None
    names = sorted(values)
    too_few = [n for n in names if len(values[n]) < 5]
    if too_few:
        raise ValueError(f'each measure needs at least 5 training values; too few for {too_few}')
    mean, std, cuts = [], [], []
    for name in names:
        v = np.asarray(values[name], np.float64)
        mean.append(float(v.mean()))
        s = float(v.std())
        std.append(s if s > 1e-12 else 1.)
        cuts.append([float(np.quantile(v, q)) for q in (0.2, 0.4, 0.6, 0.8)])
    return {'names': names, 'mean': mean, 'std': std, 'cuts': cuts, 'levels': 5,
            'fitted_on_values': {n: len(values[n]) for n in names}}


def _encode_rows(torch, items, device, spec=None, embedding_provider=None):
    features, groups, labels = [], [], []
    for row in items:
        x, g, candidates, _ = encode(row['request'], spec, embedding_provider=embedding_provider,
                                     require_embeddings=True)
        gold = row['expected']
        op = gold['operation']
        target = gold.get(op.lower() + '_target')
        matches = [i for i, c in enumerate(candidates) if (c['operation'], c['target']) == (op, target)]
        if not matches:
            raise ValueError(f'example {row.get("id")}: expected action {op!r} is not among the offered actions')
        features.append(x)
        groups.append(g)
        labels.append(matches[0])
    maximum = max(len(x) for x in features)
    width = features[0].shape[1]
    xx = np.zeros((len(items), maximum, width), np.float32)
    gg = np.zeros((len(items), maximum), np.int64)
    mm = np.zeros((len(items), maximum), bool)
    for i, (x, g) in enumerate(zip(features, groups)):
        xx[i, :len(x)] = x
        gg[i, :len(x)] = g
        mm[i, :len(x)] = True
    return tuple(torch.as_tensor(v, device=device) for v in [xx, gg, mm, np.array(labels)]), width


def _brier(torch, p, y):
    q = torch.nn.functional.one_hot(y, p.shape[1]).float()
    return ((p - q) ** 2).sum(-1).mean()


def _assess(torch, model, part):
    x, g, m, y = part
    loss = 0.
    with torch.inference_mode():
        for start in range(0, len(x), 128):
            sl = slice(start, start + 128)
            p, _ = _probabilities(torch, model(x[sl], m[sl]), g[sl], m[sl])
            loss += float(_brier(torch, p, y[sl])) * len(x[sl])
    return loss / len(x)


def _fit_one(torch, initial, train, validation, steps, seed, log):
    model = copy.deepcopy(initial)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0001)
    rng = torch.Generator(device=train[0].device).manual_seed(seed + 2121)
    rewards = torch.Generator(device=train[0].device).manual_seed(seed + 7171)
    x, g, mask, y = train
    best, weights, events, best_step = float('inf'), copy.deepcopy(model.state_dict()), [], 0
    started = time.perf_counter()
    for step in range(steps + 1):
        if step % 100 == 0 or step == steps:
            val = _assess(torch, model, validation)
            events.append({'step': step, 'validation_brier': val})
            if step > 0 and val < best:
                best, weights, best_step = val, copy.deepcopy(model.state_dict()), step
            log({'seed': seed, 'step': step, 'validation_brier': round(val, 6)})
        if step == steps:
            break
        batch = torch.randint(len(x), (96,), generator=rng, device=x.device)
        p, _ = _probabilities(torch, model(x[batch], mask[batch]), g[batch], mask[batch])
        q = torch.nn.functional.one_hot(y[batch], p.shape[1]).float()
        reward = 2 * (q - p).detach()
        baseline = (p.detach() * reward).sum(-1, keepdim=True)
        sampled = torch.multinomial(p.detach(), 32, replacement=True, generator=rewards)
        loss = -((reward - baseline).gather(1, sampled) * p.clamp_min(1e-30).log().gather(1, sampled)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.load_state_dict(weights)
    model.eval()
    return model, {'seed': seed, 'steps_run': steps, 'selected_step': best_step,
                   'seconds': time.perf_counter() - started, 'validation_brier': best, 'events': events}


def _train_weights(torch, splits, device, spec, provider, steps, seed, log):
    parts = {}
    for name, items in splits.items():
        parts[name], width = _encode_rows(torch, items, device, spec, provider)
    torch.manual_seed(seed)
    initial = _ranker(torch, width).to(device)
    model, record = _fit_one(torch, initial, parts['train'], parts['validation'], steps, seed, log)
    cx, cg, cm, cy = parts['calibration']
    with torch.inference_mode():
        scores = torch.cat([model(cx[i:i + 128], cm[i:i + 128]) for i in range(0, len(cx), 128)])
        temperatures = np.geomspace(.5, 3., 25)
        losses = [float(_brier(torch, _probabilities(torch, scores, cg, cm, float(t))[0], cy)) for t in temperatures]
    temperature = float(temperatures[int(np.argmin(losses))])
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    arrays['temperature'] = np.array(temperature)
    return arrays, {'temperature': temperature, 'parameters': sum(p.numel() for p in model.parameters()),
                    'training': record, 'calibration_brier': min(losses)}


def fit_rows(rows, out, steps=600, seed=31, card=None, quiet=False, *, embedding_provider=None, ignore_enabled=False):
    """Train from protocol rows {"id", "request", "expected": {"operation", "<op>_target"?}}; returns a Decider."""
    torch = _torch()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = (lambda record: None) if quiet else (lambda record: print(json.dumps(record), flush=True))
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    splits = {'train': [], 'validation': [], 'calibration': []}
    for row in rows:
        request = row['request']
        operation = request['questions']['operation']
        criteria = operation['criteria']
        if not ignore_enabled and ('ignore' in criteria or row['expected']['operation'] == 'ignore'):
            raise ValueError("label 'ignore' requires ignore_enabled=True")
        if len(criteria) > 8 and not ignore_enabled:
            raise ValueError('offer at most 8 ordinary actions')
        if ignore_enabled:
            criteria = dict(criteria)
            criteria.setdefault('ignore', 'Not a command.')
            if len(criteria) > 9:
                raise ValueError('offer at most 8 ordinary actions plus ignore')
            operation = dict(operation, criteria=criteria)
            row = dict(row, request=dict(request, questions=dict(request['questions'], operation=operation)))
        splits[row.get('split') or split_for(row['id'])].append(row)
    if min(len(v) for v in splits.values()) == 0:
        raise ValueError('need enough examples for train/validation/calibration splits (about 100 or more)')
    spec = measure_spec(splits['train'])
    if ignore_enabled and spec and any(len(row['request']['questions']['operation']['criteria']) == 9
                    for items in splits.values() for row in items):
        spec['slots'] = 9
    card = dict(card or {})
    for key in ('ignore_enabled', 'a2'):
        card.pop(key, None)
    if ignore_enabled:
        card['ignore_enabled'] = True
        if card.get('actions') is not None:
            card['actions'] = dict(card['actions'])
            card['actions'].setdefault('ignore', 'Not a command.')
    if embedding_provider is not None:
        arrays, stats = _train_weights(torch, splits, device, spec, embedding_provider, steps, seed, log)
        a2_arrays, a2_stats = arrays, stats
    arrays, stats = _train_weights(torch, splits, device, spec, None, steps, seed, log)
    if embedding_provider is not None:
        a2_path = out / 'weights-a2.npz'
        np.savez_compressed(a2_path, **a2_arrays)
        card['a2'] = dict(a2_stats, weights=a2_path.name, sha256=sha(a2_path))
    path = out / 'weights.npz'
    np.savez_compressed(path, **arrays)
    card.update(stats)
    card.update({'weights': path.name, 'sha256': sha(path),
                 'examples': {k: len(v) for k, v in splits.items()}, 'device': device, 'torch': torch.__version__,
                 'created_at': datetime.now(timezone.utc).isoformat(),
                 'initialization': 'random (no pretrained weights)'})
    if spec is not None:
        card['measures'] = spec
    (out / 'decider.json').write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding='utf8')
    return Decider(str(out), embedding_provider=embedding_provider)


def fit(examples, actions, goal='', out='my_decider', steps=600, seed=31, name=None, quiet=False, *,
        embedding_provider=None, ignore_enabled=False):
    """Train a decider from (situation sentence, action name) pairs. Returns a ready Decider."""
    if 'ignore' in (actions or {}) and not ignore_enabled:
        raise ValueError("label 'ignore' requires ignore_enabled=True")
    if not actions or len(set(actions) - {'ignore'}) > 8:
        raise ValueError('offer between 1 and 8 actions: {name: short description}')
    if ignore_enabled:
        actions = dict(actions)
        actions.setdefault('ignore', 'Not a command.')
    rows = []
    for i, item in enumerate(examples):
        state, action = (item['state'], item['action']) if isinstance(item, dict) else item
        measures = item.get('measures') if isinstance(item, dict) else None
        if action == 'ignore' and not ignore_enabled:
            raise ValueError("label 'ignore' requires ignore_enabled=True")
        if action not in actions:
            raise ValueError(f'example {i}: action {action!r} is not in actions')
        row_id = f'ex{i:07d}:' + hashlib.sha256(state.encode()).hexdigest()[:8]
        rows.append({'id': row_id, 'request': build_request(state, actions, goal, measures=measures,
                                                           ignore_enabled=ignore_enabled),
                     'expected': {'operation': action}})
    card = {'name': name or Path(out).name, 'actions': dict(actions), 'goal': goal,
            'url': 'sim://custom', 'title': '', 'model': 'simthinkd'}
    return fit_rows(rows, out, steps=steps, seed=seed, card=card, quiet=quiet,
                    embedding_provider=embedding_provider, ignore_enabled=ignore_enabled)


def fit_dir(data, out, steps=600, seed=31, quiet=False, *, embedding_provider=None, ignore_enabled=False):
    """Train from a folder holding train/validation/calibration .jsonl.gz protocol rows."""
    rows = []
    for split in ['train', 'validation', 'calibration']:
        with gzip.open(Path(data) / f'{split}.jsonl.gz', 'rt', encoding='utf8') as stream:
            rows += [dict(json.loads(line), split=split) for line in stream]
    first = rows[0]['request']
    card = {'name': Path(out).name, 'goal': first['questions']['operation'].get('instructions', {}).get('goal', ''),
            'actions': {k: (v.get('description') if isinstance(v, dict) else v)
                        for k, v in first['questions']['operation']['criteria'].items()},
            'url': first['state']['page'].get('url', 'sim://custom'), 'title': first['state']['page'].get('title', ''),
            'model': first.get('model', 'simthinkd'),
            'data_sha256': {s: sha(Path(data) / f'{s}.jsonl.gz') for s in ['train', 'validation', 'calibration']}}
    return fit_rows(rows, out, steps=steps, seed=seed, card=card, quiet=quiet,
                    embedding_provider=embedding_provider, ignore_enabled=ignore_enabled)
