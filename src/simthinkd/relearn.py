"""Relearning loop: when the router hands over too often, ask the teacher (a large model) about those cases, retrain the
decider on old + new examples, hot-swap it into the router, and append one line to a log.

    from simthinkd import HandoffMonitor, Router, relearn
    router = Router(decider, skills, monitor=HandoffMonitor())          # sealed v2.2 trigger: 10 routes, rate 0.5, 3 no-progress
    ...                                                                 # route as usual
    if router.monitor.fired:
        report = relearn(router, teacher, router.take_handed_over() + more_observations,
                         base_examples=old_examples, out='models/router_v2', log='relearn.jsonl')

`teacher(observation)` returns the label the decider should have given (a state name), or None to skip that case. The
teacher is your large model or a person; this module never calls a network itself. Labels must stay within 8 in total
(the decider's limit). Training is `simthinkd.fit` (needs simthinkd[train]); pass `trainer=` to use your own.

Safety options (0.6.0.dev0, all off by default, so a call without them behaves as in 0.5.0; see docs/RELEARN_SAFETY.md):
  archive=folder     keep every training set on disk and merge the last one in automatically (no base_examples needed)
  descriptions={..}  real descriptions for new labels; placeholder='warn' or 'refuse' when a label would get 'State X.'
  holdout=[..], max_drop=0.05   compare old and new decider on the same held-out shots; a bigger drop keeps the old one

Measured in experiment v2.2 (a redesigned sign-in site): 36 teacher calls over 12 runs, then about 10 s of CPU training.
"""
import hashlib
import json
import os
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from .router import SkillTable

RELEARN_SCHEMA = 'simthinkd-relearn/1'
RELEARN_SCHEMA_SAFETY = 'simthinkd-relearn/2'   # used only when a safety option was given
ARCHIVE_SCHEMA = 'simthinkd-relearn-archive/1'
PLACEHOLDER_MODES = ('allow', 'warn', 'refuse')


@dataclass(frozen=True)
class RelearnReport:
    at: str
    trigger: dict
    teacher_calls: int
    teacher_skipped: int
    new_examples: int
    examples: int
    labels: tuple
    teach_seconds: float
    train_seconds: float
    old_sha256: str
    new_sha256: str
    out: str
    swapped: bool = True
    safety: dict = None

    def to_dict(self):
        d = dict(asdict(self), labels=list(self.labels))
        if self.safety is None:     # no safety option used: the same line as 0.5.0
            d.pop('swapped')
            d.pop('safety')
            return dict(d, schema=RELEARN_SCHEMA)
        return dict(d, schema=RELEARN_SCHEMA_SAFETY)


def placeholder_description(label):
    """The description relearn gives a label nobody described (0.5.0 behaviour)."""
    return f'State {label}.'


def is_placeholder(label, description):
    return not isinstance(description, str) or not description.strip() or description == placeholder_description(label)


def _sha_text(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def _example_lines(examples):
    return ''.join(json.dumps({'sentence': s, 'label': lab}, ensure_ascii=False) + '\n' for s, lab in examples)


def _write_atomic(path, text):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf8', newline='\n')
    os.replace(tmp, path)


class _Archive:
    """Folder that keeps every training set: examples_NNNN.jsonl (accepted), rejected_NNNN.jsonl (kept the old decider),
    and current.json pointing at the set the router's decider was trained on."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.pointer = self.folder / 'current.json'

    def load(self, decider_sha):
        if not self.pointer.exists():
            return [], None
        card = json.loads(self.pointer.read_text(encoding='utf8'))
        if card.get('schema') != ARCHIVE_SCHEMA:
            raise ValueError(f'{self.pointer} is not a relearn archive pointer ({ARCHIVE_SCHEMA})')
        if card.get('decider_sha256') != decider_sha:
            raise ValueError(f'the archive in {self.folder} belongs to decider {str(card.get("decider_sha256"))[:12]}, '
                             f'but the router runs {str(decider_sha)[:12]}; use another archive folder')
        path = self.folder / card['examples']
        text = path.read_text(encoding='utf8')
        if _sha_text(text) != card.get('examples_sha256'):
            raise ValueError(f'archived examples {path.name} do not match the SHA-256 in current.json')
        examples = []
        for i, line in enumerate(text.splitlines()):
            if line.strip():
                item = json.loads(line)
                examples.append((item['sentence'], item['label']))
        if len(examples) != card.get('count'):
            raise ValueError(f'archived examples {path.name}: {len(examples)} lines, current.json says {card.get("count")}')
        return examples, card['examples']

    def _next(self):
        numbers = [int(p.stem.split('_')[-1]) for p in self.folder.glob('*_[0-9][0-9][0-9][0-9].jsonl')]
        return max(numbers, default=0) + 1

    def save(self, examples, decider_sha, accepted):
        self.folder.mkdir(parents=True, exist_ok=True)
        name = f'{"examples" if accepted else "rejected"}_{self._next():04d}.jsonl'
        text = _example_lines(examples)
        _write_atomic(self.folder / name, text)
        if accepted:
            _write_atomic(self.pointer, json.dumps({'schema': ARCHIVE_SCHEMA, 'examples': name, 'count': len(examples),
                                                    'examples_sha256': _sha_text(text), 'decider_sha256': decider_sha,
                                                    'at': datetime.now(timezone.utc).isoformat(timespec='seconds')},
                                                   ensure_ascii=False, indent=1) + '\n')
        return name


def _accuracy(decider, shots):
    return sum(decider.decide(sentence).choice == label for sentence, label in shots) / len(shots)


def relearn(router, teacher, observations, base_examples=(), out='relearned', *, steps=600, seed=31, log=None,
            skills=None, trainer=None, force=False, quiet=True, archive=None, descriptions=None, placeholder='allow',
            holdout=None, max_drop=None):
    """Teacher labels -> retrain -> (compare) -> hot-swap -> log. Returns a RelearnReport; report.swapped says whether the
    router now uses the new decider (always True unless max_drop is set).

    observations: what the router saw (anything its adapter reads; read once). base_examples: the (sentence, label)
    pairs the current decider was trained on (read once), so the new decider keeps what the old one knew.
    skills: optional SkillTable (or mapping) merged into router.skills, e.g. new expected states after a redesign.
    force: relearn even though the router's monitor has not fired (refused otherwise).

    Safety options (default off = 0.5.0 behaviour):
    archive: folder. The last accepted training set there is merged in first (base_examples are added only where they
      are not already in it), and the new full set is written there: examples_NNNN.jsonl when swapped (current.json then
      points at it), rejected_NNNN.jsonl when the comparison kept the old decider. Refused if current.json belongs to
      another decider than the router's.
    descriptions: {label: description} for labels without one. placeholder: 'allow' (0.5.0: such a label gets
      'State <label>.'), 'warn' (same, with a warning) or 'refuse' (ValueError before any training).
    holdout: (observation, label) pairs kept out of training (observations go through the router's adapter).
      Both deciders are scored on them before the swap. max_drop: if the new accuracy is lower than the old by more than
      this (0..1), the old decider stays, the monitor is not reset and report.swapped is False."""
    monitor = getattr(router, 'monitor', None)
    if monitor is not None and not monitor.fired and not force:
        raise ValueError('the hand-over monitor has not fired; pass force=True to relearn anyway')
    if not callable(teacher):
        raise ValueError('teacher must be callable: observation -> label (or None to skip)')
    if placeholder not in PLACEHOLDER_MODES:
        raise ValueError(f'placeholder must be one of {PLACEHOLDER_MODES}, got {placeholder!r}')
    if descriptions is not None and not isinstance(descriptions, dict):
        raise ValueError('descriptions must be a {label: description} dict')
    if max_drop is not None:
        if holdout is None:
            raise ValueError('max_drop needs holdout shots to compare the old and new decider on')
        if isinstance(max_drop, bool) or not isinstance(max_drop, (int, float)) or not 0 <= max_drop <= 1:
            raise ValueError(f'max_drop must be a number from 0 to 1, got {max_drop!r}')
    shots = None
    if holdout is not None:
        shots = []
        for i, item in enumerate(holdout):
            try:
                observation, label = item
            except (TypeError, ValueError):
                raise ValueError(f'holdout {i}: expected (observation, label), got {item!r}') from None
            shots.append((router.sentence(observation), label))
        if not shots:
            raise ValueError('holdout is empty; pass at least one (observation, label) shot or leave it out')
    observations = list(observations)
    if not observations:
        raise ValueError('relearn needs at least one observation to ask the teacher about')
    base = []
    for i, item in enumerate(base_examples):
        try:
            sentence, label = item
        except (TypeError, ValueError):
            raise ValueError(f'base example {i}: expected (sentence, label), got {item!r}') from None
        base.append((sentence, label))
    old = router.decider
    store = _Archive(archive) if archive is not None else None
    archived, archived_from = (store.load(getattr(old, 'sha256', '')) if store else ([], None))
    if store is not None:
        known = set(archived)
        base_added = [pair for pair in base if pair not in known]
        base = archived + base_added
    trigger = dict(monitor.state() if monitor is not None else {}, forced=bool(force))
    started = time.perf_counter()
    new, skipped = [], 0
    for i, observation in enumerate(observations):
        label = teacher(observation)
        if label is None:
            skipped += 1
            continue
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f'teacher answer {i} is not a label: {label!r}')
        new.append((router.sentence(observation), label))
    teach_seconds = time.perf_counter() - started
    if not new:
        raise ValueError('the teacher skipped every observation; nothing to learn')
    actions = dict(getattr(old, 'actions', None) or {})  # keep the old descriptions; new labels get a plain one
    examples = base + new
    for label, text in (descriptions or {}).items():
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f'description for {label!r} must be a non-empty sentence')
        if is_placeholder(label, actions.get(label)) and any(lab == label for _, lab in examples):
            actions[label] = text
    for _, label in examples:
        actions.setdefault(label, placeholder_description(label))
    if len(actions) > 8:
        raise ValueError(f'a decider handles at most 8 labels; relearning would need {len(actions)}: {sorted(actions)}')
    placeholders = sorted(label for label, text in actions.items() if is_placeholder(label, text))
    if placeholders and placeholder == 'refuse':
        raise ValueError(f'labels without a real description: {placeholders}; pass descriptions={{label: text}}')
    if placeholders and placeholder == 'warn':
        warnings.warn(f'relearn: labels described only by a placeholder: {placeholders}', stacklevel=2)
    preset = getattr(old, 'preset', None) or {}
    if trainer is None:
        from .train import fit as trainer
    started = time.perf_counter()
    decider = trainer(examples, actions, goal=preset.get('goal', ''), out=str(out), steps=steps, seed=seed,
                      name=Path(str(out)).name, quiet=quiet)
    train_seconds = time.perf_counter() - started
    if skills is not None:
        candidate = SkillTable(router.skills.items()).update(skills)   # raises before anything changes
    compared, swap = None, True
    if shots is not None:
        new_accuracy = _accuracy(decider, shots)
        with router._lock:                                          # the old decider may be routing right now
            old_accuracy = _accuracy(old, shots)
        trained = {sentence for sentence, _ in examples}
        drop = old_accuracy - new_accuracy
        swap = max_drop is None or drop <= max_drop + 1e-12
        compared = {'shots': len(shots), 'old_accuracy': round(old_accuracy, 6), 'new_accuracy': round(new_accuracy, 6),
                    'drop': round(drop, 6), 'max_drop': max_drop,
                    'overlap_with_training': sum(sentence in trained for sentence, _ in shots), 'kept_old': not swap}
    # written before the swap: if the disk write fails, the router keeps the old decider and the archive stays consistent
    saved = store.save(examples, getattr(decider, 'sha256', ''), accepted=swap) if store is not None else None
    if swap:
        with router._lock:                                          # model and skills change together
            router.swap(decider)
            if skills is not None:
                router.skills._skills = dict(candidate.items())            # same table object, new contents
        if monitor is not None:
            monitor.reset()
    safety = None
    if store is not None or descriptions is not None or placeholder != 'allow' or shots is not None:
        safety = {'placeholder_labels': placeholders, 'placeholder_mode': placeholder}
        if store is not None:
            safety['archive'] = {'folder': str(store.folder), 'merged_from': archived_from, 'archived_examples': len(archived),
                                 'saved': saved}
        if compared is not None:
            safety['holdout'] = compared
    report = RelearnReport(at=datetime.now(timezone.utc).isoformat(timespec='seconds'), trigger=trigger,
                           teacher_calls=len(observations), teacher_skipped=skipped, new_examples=len(new),
                           examples=len(examples), labels=tuple(sorted(actions)), teach_seconds=round(teach_seconds, 3),
                           train_seconds=round(train_seconds, 3), old_sha256=getattr(old, 'sha256', ''),
                           new_sha256=getattr(decider, 'sha256', ''), out=str(out), swapped=swap, safety=safety)
    if log is not None:
        with open(log, 'a', encoding='utf8') as stream:
            stream.write(json.dumps(report.to_dict(), ensure_ascii=False) + '\n')
    return report
