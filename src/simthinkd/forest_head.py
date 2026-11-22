"""ForestHead: a random forest on the numbers, feeding its class probabilities into SimThink D (0.6.0.dev0, off by default).

Numbers in a table are what a forest does well; choices, several questions, confidence, hand-over and relearning are
what the decider does well. A hybrid decider uses both: the forest reads the numeric measures and its probability for
each choice goes into the decider's numeric input as the measures `forest_p_<choice>`. The decider keeps its own
decision layer.

The forest's probability for a training row must come from trees that did not see that row, or the decider learns to
trust a forest that has memorised its training rows. `ForestHead.fit` therefore returns out-of-bag (OOB) probabilities:
for each training row, the average of the trees whose bootstrap sample left the row out. New rows get the whole forest.

    from simthinkd.forest_head import ForestHead, fit_hybrid, HybridDecider
    head = ForestHead(['PASS', 'SLOW_BELT'], ['speed', 'count'], params={'max_depth': 6}, seed=7)
    oob = head.fit(rows, labels)               # rows = [{'speed': 1.2, 'count': 3}, ...]; oob = (n, choices) array
    head.predict_proba([{'speed': 3.8, 'count': 1}])
    head.save('folder/forest'); ForestHead.load('folder/forest')   # SHA-256 of forest.pkl checked on load

    decider = fit_hybrid(protocol_rows, 'my_hybrid', steps=600)    # forest + decider in one folder
    HybridDecider('my_hybrid').decide(sentence, measures={'speed': 1.2, 'count': 3})

Nothing here changes `Decider`: a decider folder without a forest loads and answers exactly as before. Needs
scikit-learn (an optional dependency): `pip install scikit-learn`.
"""
import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

PREFIX = 'forest_p_'
CARD = 'forest.json'
MODEL = 'forest.pkl'
FORMAT = 'simthinkd-forest/1'


def _sklearn():
    try:
        import sklearn  # noqa: F401
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as error:
        raise ImportError('ForestHead needs scikit-learn: pip install scikit-learn') from error
    return sklearn, RandomForestClassifier


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def forest_measure_names(choices, prefix=PREFIX):
    return [prefix + str(c) for c in choices]


class ForestHead:
    """Random forest over named numeric inputs, with OOB probabilities for its own training rows.

    choices: the label names, in the order of the probability columns.
    inputs: the measure names the forest reads (column order is fixed by this list).
    params: extra RandomForestClassifier arguments (for example max_depth, min_samples_leaf).
    """

    def __init__(self, choices, inputs, params=None, seed=0, n_estimators=300):
        if not choices or len(set(choices)) != len(choices):
            raise ValueError('choices must be a non-empty list of distinct names')
        if not inputs or len(set(inputs)) != len(inputs):
            raise ValueError('inputs must be a non-empty list of distinct measure names')
        self.choices = [str(c) for c in choices]
        self.inputs = [str(k) for k in inputs]
        self.params = dict(params or {})
        for key in ('n_estimators', 'random_state', 'bootstrap', 'n_jobs', 'oob_score'):
            if key in self.params:
                raise ValueError(f'{key} is set by ForestHead itself')
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.model = None
        self.oob_counts = None
        self.sha256 = None

    # ---- input

    def matrix(self, rows):
        """rows: list of {name: number}. Every input name must be present and finite."""
        X = np.empty((len(rows), len(self.inputs)), np.float64)
        for i, row in enumerate(rows):
            for j, name in enumerate(self.inputs):
                if name not in row:
                    raise ValueError(f'row {i} has no value for forest input {name!r}')
                v = float(row[name])
                if not np.isfinite(v):
                    raise ValueError(f'row {i}: forest input {name!r} is not a finite number ({v})')
                X[i, j] = v
        return X

    def _labels(self, labels):
        index = {c: i for i, c in enumerate(self.choices)}
        bad = sorted({str(y) for y in labels if str(y) not in index})
        if bad:
            raise ValueError(f'labels not among the choices: {bad}')
        return np.asarray([index[str(y)] for y in labels], int)

    # ---- fit

    def fit(self, rows, labels):
        """Fit the forest; return the OOB probabilities of the training rows, shape (len(rows), len(choices)).

        A row's OOB probability is the mean of predict_proba of the trees whose bootstrap sample did not contain that
        row. A row that every tree saw (practically never with 300 trees) gets the class shares of the training labels;
        how many such rows there were is in `oob_counts` (count 0)."""
        _, RandomForestClassifier = _sklearn()
        X = self.matrix(rows)
        y = self._labels(labels)
        if len(X) < 2:
            raise ValueError('need at least 2 rows to fit a forest')
        model = RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.seed, n_jobs=1,
                                       bootstrap=True, **self.params)
        model.fit(X, y)
        self.model = model
        n, k = len(X), len(self.choices)
        total = np.zeros((n, k))
        counts = np.zeros(n, int)
        for tree, sampled in zip(model.estimators_, model.estimators_samples_):
            seen = np.zeros(n, bool)
            seen[sampled] = True
            unseen = np.flatnonzero(~seen)
            if len(unseen) == 0:
                continue
            total[unseen] += self._expand(tree.predict_proba(X[unseen]))
            counts[unseen] += 1
        prior = np.bincount(y, minlength=k) / len(y)
        oob = np.where(counts[:, None] > 0, total / np.maximum(counts, 1)[:, None], prior[None, :])
        self.oob_counts = counts
        return oob

    def _expand(self, P):
        """The forest (and each of its trees, which share its columns) knows only the labels present in its training
        rows; put each column in the place of its choice, zeros for choices it never saw."""
        full = np.zeros((len(P), len(self.choices)))
        full[:, np.asarray(self.model.classes_, int)] = P
        return full

    def predict_proba(self, rows):
        """Whole-forest probabilities for new rows, shape (len(rows), len(choices))."""
        if self.model is None:
            raise RuntimeError('ForestHead is not fitted')
        return self._expand(self.model.predict_proba(self.matrix(rows)))

    def measures(self, probs, prefix=PREFIX):
        """One probability row -> {'forest_p_<choice>': p} for the decider's numeric input."""
        return {prefix + c: float(p) for c, p in zip(self.choices, probs)}

    # ---- save / load

    def card(self):
        import sklearn
        return {'format': FORMAT, 'model': MODEL, 'sha256': self.sha256, 'choices': self.choices,
                'inputs': self.inputs, 'params': self.params, 'seed': self.seed, 'n_estimators': self.n_estimators,
                'sklearn': sklearn.__version__, 'prefix': PREFIX}

    def save(self, folder):
        """Write forest.pkl and forest.json (the card records the SHA-256 of forest.pkl). Returns the folder."""
        if self.model is None:
            raise RuntimeError('ForestHead is not fitted')
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / MODEL, 'wb') as stream:
            pickle.dump(self.model, stream, protocol=4)
        self.sha256 = _sha(folder / MODEL)
        (folder / CARD).write_text(json.dumps(self.card(), ensure_ascii=False, indent=1), encoding='utf8')
        return folder

    @classmethod
    def load(cls, folder, check_sha256=True):
        """Load a saved forest. The SHA-256 of forest.pkl must match the card (checked before unpickling, as
        Decider checks its weights). A card without a sha256, or check_sha256=False, loads unchecked.
        Only load forests you made or trust: forest.pkl is a pickle."""
        folder = Path(folder)
        card = json.loads((folder / CARD).read_text(encoding='utf8'))
        if card.get('format') != FORMAT:
            raise ValueError(f'not a ForestHead card: {folder / CARD}')
        path = folder / card['model']
        digest = _sha(path)
        recorded = card.get('sha256')
        if check_sha256 and recorded is not None and digest != recorded:
            raise RuntimeError(f'forest file {path.name} does not match the SHA-256 recorded in {CARD} '
                               f'({digest[:12]} != {str(recorded)[:12]}); pass check_sha256=False to load it anyway')
        head = cls(card['choices'], card['inputs'], card.get('params'), card.get('seed', 0),
                   card.get('n_estimators', 300))
        with open(path, 'rb') as stream:
            head.model = pickle.load(stream)
        head.sha256 = digest
        return head


# ---------------------------------------------------------------- training a hybrid decider

def _choices_of(row):
    return list(row['request']['questions']['operation']['criteria'])


def _with_measures(row, extra):
    out = copy.deepcopy(row)
    state = out['request']['state']
    state['measures'] = dict(state.get('measures') or {}, **extra)
    return out


def fit_hybrid(rows, out, *, forest_params=None, forest_seed=0, forest_inputs=None, n_estimators=300,
               steps=600, seed=31, card=None, quiet=False, head=None):
    """Train a forest on the numbers and a decider on (sentence + numbers + forest probabilities); returns a
    HybridDecider. Needs PyTorch and scikit-learn.

    rows: protocol rows as for simthinkd.train.fit_rows ({"id", "request" with state.measures, "expected", "split"?}).
    Which rows train the forest:
      - rows with a "forest_id" (rows that share one forest_id are one forest example: the same shot repeated with a
        weight, for instance; their measures and labels must agree);
      - if no row has a forest_id: every row of the train split, each its own example.
    The forest sees its examples in the order they first appear in rows (bootstrap draws depend on that order).
    Forest training rows get the forest's OOB probability; every other row (validation, calibration, extra
    synthetic rows without forest_id) gets the whole forest's probability, which is also honest because the forest
    never saw them. The probabilities go in as measures forest_p_<choice>; the decider is then trained by fit_rows.
    head: an already fitted ForestHead is not accepted (its OOB is unknown); pass settings instead.
    """
    from .train import fit_rows, split_for
    if head is not None:
        raise ValueError('fit_hybrid fits its own forest; pass forest_params / forest_seed instead of a head')
    rows = list(rows)
    if not rows:
        raise ValueError('no rows')
    choices = _choices_of(rows[0])
    for row in rows:
        if _choices_of(row) != choices:
            raise ValueError('fit_hybrid needs the same choices in every row')
        names = set(row['request']['state'].get('measures') or {})
        clash = sorted(n for n in names if n.startswith(PREFIX))
        if clash:
            raise ValueError(f'row {row.get("id")}: measure names starting with {PREFIX!r} are reserved: {clash}')
    keyed = [r for r in rows if r.get('forest_id') is not None]
    if keyed:
        examples = {}
        for r in keyed:
            fid = str(r['forest_id'])
            m, y = r['request']['state'].get('measures') or {}, r['expected']['operation']
            if fid in examples and (examples[fid][0] != m or examples[fid][1] != y):
                raise ValueError(f'rows with forest_id {fid!r} differ in measures or label')
            examples.setdefault(fid, (m, y))
        row_key = lambda r: str(r['forest_id']) if r.get('forest_id') is not None else None  # noqa: E731
    else:
        examples = {}
        for r in rows:
            if (r.get('split') or split_for(r['id'])) == 'train':
                examples[str(r['id'])] = (r['request']['state'].get('measures') or {}, r['expected']['operation'])
        row_key = lambda r: str(r['id']) if str(r['id']) in examples else None  # noqa: E731
    if not examples:
        raise ValueError('no forest training rows')
    order = list(examples)   # first appearance in rows: the same rows in the same order give the same forest
    inputs = list(forest_inputs) if forest_inputs else sorted(set().union(*(set(examples[k][0]) for k in order)))
    head = ForestHead(choices, inputs, forest_params, forest_seed, n_estimators)
    oob = head.fit([examples[k][0] for k in order], [examples[k][1] for k in order])
    oob_of = dict(zip(order, oob))
    others = [r for r in rows if row_key(r) is None]
    full = head.predict_proba([r['request']['state'].get('measures') or {} for r in others]) if others else []
    full_of = {id(r): p for r, p in zip(others, full)}
    augmented = [_with_measures(r, head.measures(oob_of[row_key(r)] if row_key(r) is not None else full_of[id(r)]))
                 for r in rows]
    out = Path(out)
    fit_rows([{k: v for k, v in r.items() if k != 'forest_id'} for r in augmented], out, steps=steps, seed=seed,
             card=card, quiet=quiet)
    head.save(out / 'forest')
    decider_card = json.loads((out / 'decider.json').read_text(encoding='utf8'))
    decider_card['hybrid'] = {'forest': 'forest', 'forest_sha256': head.sha256, 'prefix': PREFIX,
                              'inputs': head.inputs, 'choices': head.choices,
                              'forest_rows': len(order), 'oob_rows_without_trees': int((head.oob_counts == 0).sum())}
    (out / 'decider.json').write_text(json.dumps(decider_card, ensure_ascii=False, indent=1), encoding='utf8')
    return HybridDecider(str(out))


# ---------------------------------------------------------------- using a hybrid decider

class HybridDecider:
    """A decider folder with a forest next to it (made by fit_hybrid). The forest reads the measures, its
    probabilities are added as forest_p_<choice>, and the decider answers as usual (decide, predict, ask...).

    Both files are checked: the decider's weights against decider.json (as Decider does) and forest.pkl against
    forest.json and against the forest_sha256 recorded in decider.json."""

    def __init__(self, folder, check_sha256=True):
        from .core import Decider
        folder = Path(folder)
        self.decider = Decider(str(folder), check_sha256=check_sha256)
        hybrid = self.decider.preset.get('hybrid')
        if not hybrid:
            raise ValueError(f'{folder} has no forest (decider.json has no "hybrid" entry); use Decider')
        self.forest = ForestHead.load(folder / hybrid['forest'], check_sha256=check_sha256)
        if check_sha256 and hybrid.get('forest_sha256') not in (None, self.forest.sha256):
            raise RuntimeError('forest.pkl does not match the forest_sha256 recorded in decider.json')
        self.prefix = hybrid.get('prefix', PREFIX)
        self.sha256 = self.decider.sha256

    @property
    def actions(self):
        return self.decider.actions

    @property
    def measure_names(self):
        return self.decider.measure_names

    def forest_measures(self, measures):
        """{name: number} -> the same dict plus forest_p_<choice> from the whole forest."""
        if not measures:
            raise ValueError('a hybrid decider needs the measures its forest reads: ' + ', '.join(self.forest.inputs))
        p = self.forest.predict_proba([measures])[0]
        return dict(measures, **self.forest.measures(p, self.prefix))

    def with_forest(self, body):
        """A protocol request with the forest probabilities added to state.measures (the input is not changed)."""
        out = copy.deepcopy(body)
        state = out['state']
        state['measures'] = self.forest_measures(state.get('measures') or {})
        return out

    def request(self, state, actions=None, goal=None, tick=0, recent_actions=None, measures=None):
        return self.decider.request(state, actions, goal, tick, recent_actions, measures=self.forest_measures(measures))

    def decide(self, state, actions=None, goal=None, tick=0, recent_actions=None, measures=None):
        return self.decider.decide(state, actions, goal, tick, recent_actions, measures=self.forest_measures(measures))

    def predict(self, body):
        return self.decider.predict(self.with_forest(body))

    def predict_batch(self, bodies):
        return self.decider.predict_batch([self.with_forest(b) for b in bodies])

    def ask(self, body):
        return self.decider.ask(self.with_forest(body))

    def ask_batch(self, bodies):
        return self.decider.ask_batch([self.with_forest(b) for b in bodies])

    def __repr__(self):
        return f'HybridDecider({self.decider.preset["name"]!r}, sha256={self.sha256[:12]}, forest={self.forest.sha256[:12]})'
