"""High-level API: load a decider, ask it for one action, get the choice, probabilities and time.

    from simthinkd import Decider
    d = Decider("doom-defend")
    print(d.decide("seen: Demon left a30 d5 | enemies 1 | sway left | gun ready | ammo25"))

A decider is a weights file (about 1 MB, 265,665 parameters) plus the action set and goal it was trained with
(a "preset"). Your own deciders come from `simthinkd.fit(...)`; they carry their preset inside the weights folder.
"""
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .policy import Policy

WEIGHTS = Path(__file__).resolve().parent / 'weights'

DOOM_DEFEND_ACTIONS = {
    'TURN_LEFT': 'Turn left toward the target.',
    'TURN_RIGHT': 'Turn right toward the target.',
    'ATTACK': 'Shoot now, standing still.',
    'STRAFE_LEFT': 'Sidestep left without shooting.',
    'STRAFE_RIGHT': 'Sidestep right without shooting.',
    'ATTACK_STRAFE_LEFT': 'Shoot while sidestepping left.',
    'ATTACK_STRAFE_RIGHT': 'Shoot while sidestepping right.',
}
DOOM_CORRIDOR_ACTIONS = {
    'MOVE_LEFT': 'Sidestep left, away from fire.',
    'MOVE_RIGHT': 'Sidestep right, away from fire.',
    'ATTACK': 'Shoot now; an enemy is lined up ahead.',
    'MOVE_FORWARD': 'Advance down the corridor toward the armor.',
    'MOVE_BACKWARD': 'Back off from what is in front.',
    'TURN_LEFT': 'Turn left toward something on the left.',
    'TURN_RIGHT': 'Turn right toward something on the right.',
}

PRESETS = {
    'doom-defend': {
        'weights': 'doom-defend.npz',
        'sha256': 'a814587e03478f451f1ab478558de7e076dbe9a3de9cb2ee4cc84124cdfa2a19',
        'model': 'doom-showcase-s1', 'url': 'doom://defend_the_center/showcase', 'title': 'defend the center tick {tick}',
        'goal': 'Aim, shoot and sway to survive the horde.', 'actions': DOOM_DEFEND_ACTIONS,
        'about': 'ViZDoom defend_the_center: aim, shoot and sway against a horde.',
        'example': 'seen: Demon left a30 d5 | enemies 1 | sway left | gun ready | ammo25',
    },
    'doom-corridor': {
        'weights': 'doom-corridor.npz',
        'sha256': 'a164d90514f172ff2f1ac9452aaf83a637ffd8ef3136d0f553179e5c7ab035d8',
        'model': 'doom-corridor', 'url': 'doom://deadly_corridor', 'title': 'deadly corridor tick {tick}',
        'goal': 'Clear the corridor and reach the green armor.', 'actions': DOOM_CORRIDOR_ACTIONS,
        'about': 'ViZDoom deadly_corridor: clear the corridor and reach the armor.',
        'example': 'enemies: ShotgunGuy left near offset15 ; Zombieman right near offset15 | goal: armor ahead distant | body healthy | ammo stocked',
    },
}


def build_request(state, actions, goal, *, url='sim://custom', title='', model='simthinkd', recent_actions=None,
                  measures=None, ignore_enabled=False):
    """Turn (situation sentence, {action: description}, goal) into a decision request (see PROTOCOL.md).
    `measures` (optional) is {name: number}: the situation's numbers. Only a decider that learned measures uses them."""
    if not isinstance(state, str) or not state.strip():
        raise ValueError('state must be a non-empty sentence describing the situation')
    if not actions or len(actions) > (9 if ignore_enabled and 'ignore' in actions else 8):
        raise ValueError('offer between 1 and 8 actions')
    request = {
        'model': model,
        'state': {'page': {'url': url, 'title': title, 'text': state},
                  'elements': [{'id': name, 'role': 'button', 'label': name} for name in actions],
                  'recent_actions': list(recent_actions or [])},
        'questions': {'operation': {'type': 'choice',
                                    'criteria': {name: {'element': f'[button] {name}', 'description': why}
                                                 for name, why in actions.items()},
                                    'instructions': {'goal': goal}}},
    }
    if measures is not None:
        if not isinstance(measures, dict) or not measures:
            raise ValueError('measures must be a non-empty {name: number} dict')
        request['state']['measures'] = {str(k): float(v) for k, v in measures.items()}
    return request


def answer(policy, body):
    """Reply `answers` block for a protocol request (operation, and `<op>_target` when targets were offered)."""
    return answer_from(policy.predict(body))


def answer_from(predicted):
    chosen, op, conditional, joint, rows, operations = predicted
    op_probs = {key: float(op[i]) for i, key in enumerate(operations)}
    top = max(op_probs, key=op_probs.get)
    answers = {'operation': {'choice': top, 'probabilities': op_probs, 'confidence': op_probs[top]}}
    group = operations.index(top)
    targets = [(r['target'], float(joint[i])) for i, r in enumerate(rows) if r['group'] == group and r['target'] is not None]
    if targets:
        total = sum(p for _, p in targets) or 1.0
        probs = {t: p / total for t, p in targets}
        best = max(probs, key=probs.get)
        answers[top.lower() + '_target'] = {'choice': best, 'probabilities': probs, 'confidence': probs[best]}
    return answers


def _question_body(body, question):
    """One general question as an operation-style request on the same state: each criterion becomes one row."""
    kind, crit = question.get('type', 'choice'), question.get('criteria')
    if kind == 'score':
        levels = list(crit.values()) if isinstance(crit, dict) else list(crit or [])
        if not 2 <= len(levels) <= 10:
            raise ValueError('a score question needs 2 to 10 levels')
        crit = {str(i + 1): level for i, level in enumerate(levels)}
    elif kind == 'noul':
        crit = crit or {'true': 'Yes.', 'false': 'No.'}
        if set(crit) != {'true', 'false'}:
            raise ValueError('a noul question has exactly the criteria true and false')
    elif kind != 'choice' or not crit:
        raise ValueError(f'question type must be choice, score or noul with criteria (got {kind!r})')
    return {'state': body['state'],
            'questions': {'operation': {'type': 'choice', 'criteria': crit, 'instructions': question.get('instructions', {})}}}


def _general_answer(kind, predicted):
    op, keys = predicted[1], predicted[5]
    probs = {k: float(op[i]) for i, k in enumerate(keys)}
    best = max(probs, key=probs.get)
    if kind == 'noul':
        return {'type': 'noul', 'noul': probs['true'], 'probabilities': probs}
    if kind == 'score':
        return {'type': 'score', 'score': int(best), 'probabilities': probs, 'confidence': probs[best]}
    return {'type': 'choice', 'choice': best, 'probabilities': probs, 'confidence': probs[best]}


def _jobs(body):
    """(name, type) per block: the operation question with its `<op>_target` companions is one coupled block (name None);
    every other question is its own block."""
    qs = body.get('questions', {})
    coupled = {'operation'} | {op.lower() + '_target' for op in qs.get('operation', {}).get('criteria', {})}
    jobs = [(None, None)] if 'operation' in qs else []
    return jobs + [(name, q.get('type', 'choice')) for name, q in qs.items() if name not in coupled]


@dataclass(frozen=True)
class Decision:
    choice: str
    confidence: float
    probabilities: dict = field(repr=False)
    ms: float = 0.0

    def __str__(self):
        return f'{self.choice} ({self.confidence:.0%}, {self.ms:.2f} ms)'


class Decider:
    """A trained decider. `Decider("doom-defend")`, `Decider("path/to/folder_or.npz")`.

    check_sha256 (0.6.0.dev0, default True): a folder's card (decider.json) records the SHA-256 of its weights file; a
    weights file that does not match is refused (RuntimeError), as the shipped presets always were. 0.5.0 did not check
    folders; check_sha256=False loads as 0.5.0 did. A card without a recorded "sha256" loads unchecked, as before."""

    def __init__(self, name_or_path='doom-defend', check_sha256=True, *, embedding_provider=None):
        preset = PRESETS.get(name_or_path)
        if preset:
            path = WEIGHTS / preset['weights']
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != preset['sha256']:
                raise RuntimeError(f'weights file {path.name} does not match its recorded SHA-256')
            self.preset = dict(preset, name=name_or_path)
        else:
            path = Path(name_or_path)
            if path.is_dir():
                card = json.loads((path / 'decider.json').read_text(encoding='utf8'))
                self.preset = dict(card, name=card.get('name', path.name))
                path = path / card['weights']
                recorded = card.get('sha256')
                if check_sha256 and recorded is not None:
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    if digest != recorded:
                        raise RuntimeError(f'weights file {path.name} does not match the SHA-256 recorded in decider.json '
                                           f'({digest[:12]} != {str(recorded)[:12]}); pass check_sha256=False to load it anyway')
            else:
                self.preset = {'name': path.stem, 'actions': None, 'goal': '', 'url': 'sim://custom', 'title': '',
                               'model': path.stem}
        self.policy = Policy(path, spec=self.preset.get('measures'))
        self.ignore_enabled = self.preset.get('ignore_enabled', False)
        if embedding_provider is not None:
            info = self.preset.get('a2')
            if not info:
                raise ValueError('embedding_provider needs a decider trained with A2 weights')
            if not callable(embedding_provider):
                raise TypeError('embedding_provider must be callable')
            a2 = Policy(path.parent / info['weights'], spec=self.policy.spec)
            if check_sha256 and a2.digest != info['sha256']:
                raise RuntimeError('A2 weights do not match the recorded SHA-256')
            from .embeddings import WIDTH
            if a2.w['local.weight'].shape[1] != self.policy.w['local.weight'].shape[1] + 3 * WIDTH:
                raise ValueError('A2 feature width does not match the base decider')
            self.policy.a2 = a2
            self.policy.embedding_provider = embedding_provider
        self.sha256 = self.policy.digest

    @property
    def actions(self):
        return dict(self.preset['actions'] or {})

    @property
    def measure_names(self):
        """Names of the numbers this decider takes (empty for a decider that learned text only)."""
        spec = self.policy.spec
        return list(spec['names']) if spec else []

    def request(self, state, actions=None, goal=None, tick=0, recent_actions=None, measures=None):
        actions = actions or self.preset['actions']
        if not actions:
            raise ValueError('this decider has no stored action set; pass actions={name: description}')
        if measures is not None and self.policy.spec is None:
            raise ValueError('this decider learned no measures; pass measures only to a decider trained with them')
        return build_request(state, actions, self.preset['goal'] if goal is None else goal,
                             url=self.preset.get('url', 'sim://custom'),
                             title=self.preset.get('title', '').format(tick=tick),
                             model=self.preset.get('model', 'simthinkd'), recent_actions=recent_actions,
                             measures=measures, ignore_enabled=self.ignore_enabled)

    def predict(self, body):
        """Protocol-level call: request dict in, `answers` dict out (same as the HTTP server)."""
        return answer(self.policy, body)

    def predict_batch(self, bodies):
        """predict() for many requests at once; the network runs once over all of them."""
        return [answer_from(p) for p in self.policy.predict_batch(bodies)]

    def ask(self, body):
        """Several questions about one situation in one call (choice, score, noul). See docs/PARALLEL.md."""
        return self.ask_batch([body])[0]

    def ask_batch(self, bodies):
        """ask() for many requests; every question of every request goes through one padded network pass."""
        bodies = list(bodies)
        if not bodies:
            return []
        jobs, requests = [], []
        for i, body in enumerate(bodies):
            body_jobs = _jobs(body)
            if not body_jobs:  # checked per request, so a neighbour in the batch never changes the outcome
                raise ValueError(f'request {i} has no question to answer')
            for name, kind in body_jobs:
                jobs.append((i, name, kind))
                requests.append(body if name is None else _question_body(body, body['questions'][name]))
        out = [{'answers': {}, 'meta': {'questions': 0}} for _ in bodies]
        for (i, name, kind), predicted in zip(jobs, self.policy.predict_batch(requests)):
            out[i]['answers'].update(answer_from(predicted) if name is None else {name: _general_answer(kind, predicted)})
            out[i]['meta']['questions'] += 1
        return out

    def decide(self, state, actions=None, goal=None, tick=0, recent_actions=None, measures=None):
        """One decision for one situation sentence. Returns a Decision (choice, confidence, probabilities, ms).
        `measures` ({name: number}) is used only by a decider that learned measures (see measure_names)."""
        body = self.request(state, actions, goal, tick, recent_actions, measures=measures)
        start = time.perf_counter()
        op = answer(self.policy, body)['operation']
        ms = (time.perf_counter() - start) * 1000
        return Decision(op['choice'], op['confidence'], op['probabilities'], ms)

    def __repr__(self):
        return f'Decider({self.preset["name"]!r}, sha256={self.sha256[:12]})'


def available():
    """Names of the deciders that ship with the package."""
    return {name: p['about'] for name, p in PRESETS.items()}
