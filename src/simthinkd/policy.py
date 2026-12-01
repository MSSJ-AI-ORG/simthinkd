"""Goal/state/candidate encoder and portable learned policy; no task parser/oracle.

All text is consumed by deterministic hashed word/character n-gram features.
Neural projections, cross-candidate context and scores are learned from scratch.
Hash compression is lossy; this is not a general pretrained language encoder.
"""
import hashlib
import json
import math
import re
import unicodedata
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np

D = 192
OPS = ['CLICK', 'TYPE_TEXT', 'SELECT', 'WAIT', 'SCROLL_DOWN', 'SCROLL_UP', 'DONE', 'BLOCKED']
ROLES = ['link', 'button', 'textbox', 'searchbox', 'combobox', 'checkbox', 'option', 'radio']
# Numeric input (measures). Choice slots = the most choices one question may offer (build_request allows 8).
SLOTS = 8
LEVELS = 5  # five quintile levels per measure, cut points from the training rows


def measure_features(spec, measures):
    """Per-request measure vector: standardized values, then one-hot quintile level per measure.
    A measure that the request does not carry contributes zeros. Returns float32 of length 6 * len(names)."""
    names = spec['names']
    if measures is None:
        measures = {}
    if not isinstance(measures, dict):
        raise ValueError('measures must be a {name: number} dict')
    unknown = sorted(set(measures) - set(names))
    if unknown:
        raise ValueError(f'measures names not learned by this decider: {unknown}')
    z = np.zeros(len(names), np.float32)
    level = np.zeros((len(names), LEVELS), np.float32)
    for i, name in enumerate(names):
        value = measures.get(name)
        if value is None:
            continue
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f'measure {name!r} must be a finite number')
        z[i] = (number - spec['mean'][i]) / spec['std'][i]
        level[i, bisect_right(spec['cuts'][i], number)] = 1.
    return np.concatenate([z, level.ravel()]).astype(np.float32)


def tokens(text):
    return re.findall(r'\w+|[^\w\s]', unicodedata.normalize('NFKC', str(text)).lower())


@lru_cache(maxsize=60000)
def hashed(text):
    words = tokens(text)
    features = ['w:' + t for t in words]
    features += ['b:' + a + ' ' + b for a, b in zip(words, words[1:])]
    features += ['c:' + t[i:i+3] for t in words for i in range(max(0, len(t)-2))]
    result = np.zeros(D, np.float32)
    for value in features:
        number = int.from_bytes(hashlib.blake2s(value.encode(), digest_size=4).digest(), 'little')
        result[number % D] += 1 if number & 256 else -1
    result /= max(float(np.linalg.norm(result)), 1.)
    return result


def text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)


def without_indices(value):
    if isinstance(value, dict):
        return {k: without_indices(v) for k, v in value.items() if k != 'index'}
    if isinstance(value, list):
        return sorted([without_indices(v) for v in value], key=text)
    return value


def rows_for(body):
    questions = body.get('questions', {})
    if 'operation' not in questions:
        raise ValueError('This decider answers operation/target questions only')
    rows, operations = [], list(questions['operation']['criteria'])
    for group, op in enumerate(operations):
        head = op.lower() + '_target'
        if head in questions:
            for key, value in questions[head]['criteria'].items():
                rows.append({'operation': op, 'target': key, 'head': head, 'group': group, 'criterion': value})
        else:
            rows.append({'operation': op, 'target': None, 'head': None, 'group': group,
                         'criterion': {'element': op, 'description': questions['operation']['criteria'][op]}})
    if not rows or len(rows) > 1500:
        raise ValueError('Invalid offered action space')
    return rows, operations


def overlap(a, b):
    aa, bb = set(tokens(a)), set(tokens(b))
    return [len(aa & bb)/max(len(aa), 1), len(aa & bb)/max(len(bb), 1),
            float(bool(str(b)) and str(b).casefold() in str(a).casefold())]


def encode(body, spec=None, *, embedding_provider=None, require_embeddings=False):
    """Feature rows for one question. `spec` (a decider that learned measures) appends, to every row,
    the measure vector times that row's choice slot; without spec the features are exactly the text features."""
    rows, operations = rows_for(body)
    instructions = body['questions']['operation'].get('instructions', {})
    goal = text(instructions.get('goal', ''))
    state = body['state']
    if spec is None and state.get('measures') is not None:
        raise ValueError('this decider learned no measures; send the situation as text only')
    mfeat = measure_features(spec, state.get('measures')) if spec is not None else None
    page = text(state.get('page', {}))
    history = text(state.get('recent_actions', []))
    page_state = state.get('page', {}) if isinstance(state.get('page', {}), dict) else {}
    page_text = text(page_state.get('title', '')) + '\n' + text(page_state.get('text', ''))
    recent = state.get('recent_actions') if isinstance(state.get('recent_actions'), list) else []
    recent = [a for a in recent if isinstance(a, dict)]
    # Order is preserved by the caller; the last entry is the most recent action.
    recent_labels = [str(a.get('action', '')).strip().casefold() for a in recent]
    last_changed = float(bool(recent[-1].get('page_changed'))) if recent else 0.
    # Preserve all observed fields, removing only arbitrary indexing identities.
    elements = without_indices(state.get('elements', []))
    context = text(elements) + '\n' + text(instructions.get('rules', ''))
    shared = [hashed(goal), hashed(page), hashed(history), hashed(context)]
    goal_words = tokens(goal)
    result = []
    for row in rows:
        c = row['criterion']
        c = c if isinstance(c, dict) else {'element': text(c)}
        label = re.sub(r'^\[[^\]]+\]\s*', '', c.get('element', ''))
        value = text(c.get('current_value', ''))
        local = text({**c, 'element': label, 'operation': row['operation']})
        # Generic alignment windows retain order/negation context without parsing goals.
        matching = set(tokens(label + ' ' + value))
        positions = [i for i, word in enumerate(goal_words) if word in matching]
        focus = ' | '.join(' '.join(goal_words[max(0, i-3):i+4]) for i in positions)
        numeric = [float(row['operation'] == op) for op in OPS]
        numeric += [float(c.get('role') == role) for role in ROLES]
        numeric += [float(str(c.get(key, '')).lower() == flag)
                    for key in ['checked', 'selected', 'expanded'] for flag in ['true', 'false']]
        numeric += [float(bool(value)), min(len(rows), 100)/100., min(len(positions), 20)/20.]
        numeric += overlap(goal, label) + overlap(goal, value) + overlap(page, label) + overlap(history, label)
        # Generic pair interactions preserve comparison evidence before compression.
        local_hash = hashed(local)
        products = [hashed(goal)*local_hash, hashed(goal)*hashed(page), hashed(page)*local_hash]
        def char_overlap(a, b):
            def grams(v):
                v = unicodedata.normalize('NFKC', str(v)).lower()
                return {v[i:i+2] for i in range(max(0, len(v)-1)) if not v[i:i+2].isspace()}
            aa, bb = grams(a), grams(b)
            return [len(aa & bb)/max(len(aa), 1), len(aa & bb)/max(len(bb), 1)]
        numeric += char_overlap(goal, label) + char_overlap(goal, page)
        # Recency of this candidate itself: a bag overlap cannot tell order from count.
        key = label.strip().casefold()
        seen = [i for i, name in enumerate(recent_labels) if name and name == key]
        distance = len(recent_labels) - 1 - seen[-1] if seen else None
        numeric += [0. if distance is None else 1./(1.+distance),
                    min(len(seen), 5)/5.,
                    float(distance == 0),
                    float(distance == 0)*last_changed,
                    float(len(seen) >= 2),
                    min(len(recent_labels), 10)/10.]
        # DONE carries no target, so page agreement has to reach its own row explicitly.
        is_done = float(row['operation'] == 'DONE')
        page_match = overlap(goal, page_text) + char_overlap(goal, page_text)
        numeric += page_match + [is_done*v for v in page_match]
        vector = np.concatenate([*shared, hashed(local), hashed(focus), *products, np.array(numeric, np.float32)])
        if mfeat is not None:
            slots = spec.get('slots', SLOTS)
            if row['group'] >= slots:
                raise ValueError(f'the measure input supports at most {slots} choices')
            slot = np.zeros(slots, np.float32)
            slot[row['group']] = 1.
            vector = np.concatenate([vector, np.kron(slot, mfeat)])
        result.append(vector)
    features = np.stack(result)
    groups = np.array([r['group'] for r in rows], np.int64)
    if embedding_provider is not None:
        from .embeddings import EmbeddingUnavailable, embedding_rows
        try:
            extra = embedding_rows(body, operations, groups, embedding_provider)
        except EmbeddingUnavailable:
            if require_embeddings:
                raise
        else:
            features = np.concatenate([features, extra], axis=1)
    return features, groups, rows, operations


def softmax(v):
    ex = np.exp(v - np.max(v))
    return ex / ex.sum()


def distributions(scores, groups, temperature=1.):
    scores = scores / temperature
    op_scores, conditional = [], {}
    for g in sorted(set(groups.tolist())):
        where = np.flatnonzero(groups == g)
        s = scores[where]
        op_scores.append(float(np.max(s) + np.log(np.exp(s-np.max(s)).mean())))
        conditional[g] = softmax(s)
    op = softmax(np.asarray(op_scores))
    joint = np.zeros(len(scores))
    for g, p in conditional.items():
        joint[groups == g] = op[g] * p
    return op, conditional, joint


class Policy:
    def __init__(self, path, spec=None):
        self.path = Path(path)
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as saved:
            self.w = {key: saved[key].copy() for key in saved.files}
        self.temperature = float(self.w.get('temperature', 1.))
        self.spec = spec
        self.embedding_provider = None
        self.a2 = None

    def check_width(self, x):
        if x.shape[1] != self.w['local.weight'].shape[1]:
            raise ValueError(f'features have {x.shape[1]} columns, weights expect {self.w["local.weight"].shape[1]}; '
                             'the decider folder and its measure spec (decider.json) do not match the weights')

    def scores(self, x):
        self.check_width(x)
        w = self.w
        h = np.maximum(0, x @ w['local.weight'].T + w['local.bias'])
        context = np.concatenate([h.mean(0), h.max(0)])
        z = np.concatenate([h, np.broadcast_to(context, (len(h), len(context)))], axis=1)
        z = np.maximum(0, z @ w['context.weight'].T + w['context.bias'])
        return (z @ w['score.weight'].T + w['score.bias'])[:, 0]

    def predict(self, body):
        policy, encoded = self._encode(body)
        return policy.decode(encoded, policy.scores)

    def _encode(self, body):
        encoded = encode(body, self.spec, embedding_provider=self.embedding_provider)
        width = encoded[0].shape[1]
        policy = self if width == self.w['local.weight'].shape[1] else self.a2
        return policy or self, encoded

    def decode(self, encoded, scores):
        x, groups, rows, operations = encoded
        op, conditional, joint = distributions(scores if not callable(scores) else scores(x), groups, self.temperature)
        chosen_group = int(op.argmax())
        indices = np.flatnonzero(groups == chosen_group)
        chosen = rows[int(indices[conditional[chosen_group].argmax()])]
        return chosen, op, conditional, joint, rows, operations

    def scores_batch(self, blocks):
        """Scores for many encoded blocks in one padded pass. A block is the row matrix of one question;
        context pooling (mean, max) stays inside its block, so blocks never influence each other."""
        if not len(blocks):
            return []
        if any(len(b) == 0 for b in blocks):
            raise ValueError('every block needs at least one row')
        self.check_width(blocks[0])
        sizes = np.array([len(b) for b in blocks])
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        w = self.w
        # All rows of all blocks go through each layer as one matrix product; only the pooling is per block.
        h = np.maximum(0, np.concatenate(blocks) @ w['local.weight'].T + w['local.bias'])
        context = np.concatenate([np.add.reduceat(h, starts) / sizes[:, None].astype(h.dtype), np.maximum.reduceat(h, starts)], axis=1)
        z = np.concatenate([h, np.repeat(context, sizes, axis=0)], axis=1)
        z = np.maximum(0, z @ w['context.weight'].T + w['context.bias'])
        s = (z @ w['score.weight'].T + w['score.bias'])[:, 0]
        return np.split(s, np.cumsum(sizes)[:-1])

    def predict_batch(self, bodies):
        """predict() for many requests: encoding is per request, the network runs once over all of them."""
        batches = {}
        results = []
        for body in bodies:
            policy, encoded = self._encode(body)
            batches.setdefault(policy, []).append((len(results), encoded))
            results.append(None)
        for policy, batch in batches.items():
            scores = policy.scores_batch([encoded[0] for _, encoded in batch])
            for (index, encoded), score in zip(batch, scores):
                results[index] = policy.decode(encoded, score)
        return results
