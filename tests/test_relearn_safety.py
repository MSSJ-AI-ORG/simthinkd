"""Relearn safety (0.6.0.dev0, plan items 6 and 8): archive, placeholder labels, old/new comparison, card SHA-256 check.

    python -X utf8 tests/test_relearn_safety.py        (NumPy only; relearn uses a stub trainer)

Every option is off by default; the tests marked 'default' check that a call without them behaves as in 0.5.0.
"""
import json
import shutil
import tempfile
import warnings
from pathlib import Path

from simthinkd import Decider, Decision, HandoffMonitor, Router, relearn
from simthinkd.core import PRESETS, WEIGHTS

TABLE = {'LOGIN': ('FILL_LOGIN', ['PROFILE']), 'PROFILE': ('SUBMIT', ['DONE']), 'DONE': ('STOP', None, True)}
KEYS_050 = ['at', 'trigger', 'teacher_calls', 'teacher_skipped', 'new_examples', 'examples', 'labels', 'teach_seconds',
            'train_seconds', 'old_sha256', 'new_sha256', 'out', 'schema']   # a 0.5.0 log line, in order


class Stub:
    """Answers from a script: sentence -> state (confidence 1.0); unknown sentences answer the sentence itself."""

    def __init__(self, answers=None, sha='stub0', actions=None):
        self.answers, self.sha256 = dict(answers or {}), sha
        self.actions, self.preset = dict(actions or {}), {'goal': 'stub goal'}

    def decide(self, sentence):
        state = self.answers.get(sentence, sentence)
        return Decision(state, 1.0, {state: 1.0}, 0.01)


def trainer(calls, wrong=(), knows=None):
    """Stub trainer: the new decider answers every training sentence with its label, and `knows` ({sentence: state})
    beside them; sentences in `wrong` get 'DONE'."""
    def train(examples, actions, goal, out, steps, seed, name, quiet):
        calls.append({'examples': list(examples), 'actions': dict(actions)})
        answers = {s: lab for s, lab in examples}
        answers.update(knows or {})
        answers.update({s: 'DONE' for s in wrong})
        return Stub(answers, sha=f'new{len(calls)}', actions=actions)
    return train


def fired_router(sha='old'):
    r = Router(Stub({'B1': 'LOGIN', 'B2': 'LOGIN'}, sha=sha, actions={'LOGIN': 'Sign-in form'}), TABLE,
               monitor=HandoffMonitor(window=1), tau=0.9)
    r.decider.answers = {}
    r.route('unseen screen')   # unknown state -> hand-over -> monitor fires
    assert r.monitor.fired
    return r


def refused(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return True
    return False


# ------------------------------------------------------------------ default = 0.5.0
def test_default_log_line_is_the_050_line():
    calls = []
    r = fired_router()
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / 'relearn.jsonl'
        rep = relearn(r, {'B1': 'PROFILE'}.get, ['B1'], base_examples=[('A1', 'LOGIN')], out=Path(tmp) / 'm', log=log,
                      trainer=trainer(calls))
        line = json.loads(log.read_text(encoding='utf8'))
    assert list(line) == KEYS_050 and line['schema'] == 'simthinkd-relearn/1'
    assert rep.swapped and rep.safety is None and r.decider.sha256 == 'new1'
    assert calls[0]['actions'] == {'LOGIN': 'Sign-in form', 'PROFILE': 'State PROFILE.'}  # 0.5.0 placeholder kept
    assert calls[0]['examples'] == [('A1', 'LOGIN'), ('B1', 'PROFILE')]


# ------------------------------------------------------------------ item 6a: archive
def test_archive_keeps_old_examples_without_base_examples():
    calls = []
    r = fired_router()
    with tempfile.TemporaryDirectory() as tmp:
        arc = Path(tmp) / 'archive'
        log = Path(tmp) / 'relearn.jsonl'
        rep1 = relearn(r, {'B1': 'PROFILE'}.get, ['B1'], base_examples=[('A1', 'LOGIN'), ('A2', 'LOGIN')],
                       out=Path(tmp) / 'm1', trainer=trainer(calls), archive=arc, log=log)
        assert rep1.safety['archive']['saved'] == 'examples_0001.jsonl' and rep1.safety['archive']['merged_from'] is None
        pointer = json.loads((arc / 'current.json').read_text(encoding='utf8'))
        assert pointer['decider_sha256'] == 'new1' and pointer['count'] == 3
        # second relearn: the caller passes no base_examples, yet the old set is kept; a repeated base pair is not doubled
        rep2 = relearn(r, {'C1': 'DONE'}.get, ['C1'], base_examples=[('A1', 'LOGIN')], out=Path(tmp) / 'm2',
                       trainer=trainer(calls), archive=arc, force=True, log=log)
        assert calls[1]['examples'] == [('A1', 'LOGIN'), ('A2', 'LOGIN'), ('B1', 'PROFILE'), ('C1', 'DONE')]
        assert rep2.safety['archive'] == {'folder': str(arc), 'merged_from': 'examples_0001.jsonl', 'archived_examples': 3,
                                          'saved': 'examples_0002.jsonl'}
        assert (arc / 'examples_0001.jsonl').exists() and (arc / 'examples_0002.jsonl').exists()  # old sets stay
        lines = (arc / 'examples_0002.jsonl').read_text(encoding='utf8').splitlines()
        assert [json.loads(x)['label'] for x in lines] == ['LOGIN', 'LOGIN', 'PROFILE', 'DONE']
        assert all(json.loads(x)['schema'] == 'simthinkd-relearn/2' for x in log.read_text(encoding='utf8').splitlines())
        # an archive that belongs to another decider is refused before the teacher is asked
        other = fired_router(sha='someone-else')
        asked = []
        assert refused(relearn, other, lambda o: asked.append(o) or 'LOGIN', ['x'], trainer=trainer(calls), archive=arc)
        assert not asked and other.decider.sha256 == 'someone-else'
        # a changed archived file is refused
        (arc / 'examples_0002.jsonl').write_text('{"sentence": "A1", "label": "DONE"}\n', encoding='utf8')
        assert refused(relearn, r, lambda o: 'LOGIN', ['x'], trainer=trainer(calls), archive=arc, force=True)
        assert r.decider.sha256 == 'new2'


# ------------------------------------------------------------------ item 6b: placeholder descriptions
def test_placeholder_labels_refuse_warn_or_describe():
    calls = []
    r = fired_router()
    assert refused(relearn, r, lambda o: 'PROFILE', ['B1'], trainer=trainer(calls), placeholder='refuse', out='unused')
    assert not calls and r.decider.sha256 == 'old' and r.monitor.fired      # refused before training
    assert refused(relearn, r, lambda o: 'PROFILE', ['B1'], trainer=trainer(calls), placeholder='maybe', out='unused')
    assert refused(relearn, r, lambda o: 'PROFILE', ['B1'], trainer=trainer(calls), descriptions={'PROFILE': ' '},
                   out='unused')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rep = relearn(r, lambda o: 'PROFILE', ['B1'], trainer=trainer(calls), placeholder='warn', out='unused')
    assert any('PROFILE' in str(w.message) for w in caught) and rep.safety['placeholder_labels'] == ['PROFILE']
    r = fired_router()
    rep = relearn(r, lambda o: 'PROFILE', ['B1'], trainer=trainer(calls), placeholder='refuse', out='unused',
                  descriptions={'PROFILE': 'Profile form with a submit button.', 'NEVER_SEEN': 'not a training label'})
    assert calls[-1]['actions'] == {'LOGIN': 'Sign-in form', 'PROFILE': 'Profile form with a submit button.'}
    assert rep.safety['placeholder_labels'] == [] and rep.swapped


# ------------------------------------------------------------------ item 6c: compare before the swap
def test_worse_new_decider_is_not_swapped_and_is_logged():
    calls = []
    r = fired_router()
    r.decider.answers = {'H1': 'LOGIN', 'H2': 'LOGIN', 'H3': 'PROFILE'}   # old decider: 3 of 3 right on the holdout
    holdout = [('H1', 'LOGIN'), ('H2', 'LOGIN'), ('H3', 'PROFILE')]
    right = dict(holdout)
    with tempfile.TemporaryDirectory() as tmp:
        log, arc = Path(tmp) / 'relearn.jsonl', Path(tmp) / 'archive'
        rep = relearn(r, lambda o: 'LOGIN', ['B1'], trainer=trainer(calls, wrong=['H1', 'H2'], knows=right), holdout=holdout,
                      max_drop=0.05, log=log, archive=arc, out=Path(tmp) / 'm')
        line = json.loads(log.read_text(encoding='utf8'))
        assert not rep.swapped and r.decider.sha256 == 'old' and r.monitor.fired   # nothing changed, trigger pending
        h = rep.safety['holdout']
        assert h['old_accuracy'] == 1.0 and abs(h['new_accuracy'] - 1 / 3) < 1e-6 and h['kept_old'] and h['shots'] == 3
        assert line['swapped'] is False and line['schema'] == 'simthinkd-relearn/2' and line['new_sha256'] == 'new1'
        assert rep.safety['archive']['saved'] == 'rejected_0001.jsonl' and not (arc / 'current.json').exists()
        # a new decider within max_drop is swapped in (one of three shots lost = drop 1/3 <= 0.5)
        rep = relearn(r, lambda o: 'LOGIN', ['B1'], trainer=trainer(calls, wrong=['H1'], knows=right), holdout=holdout, max_drop=0.5,
                      archive=arc, out=Path(tmp) / 'm2')
        assert rep.swapped and r.decider.sha256 == 'new2' and not r.monitor.fired
        assert rep.safety['archive']['saved'] == 'examples_0002.jsonl'


def test_holdout_without_max_drop_only_measures_and_reports_overlap():
    calls = []
    r = fired_router()
    rep = relearn(r, lambda o: 'LOGIN', ['B1'], base_examples=[('H1', 'LOGIN')], trainer=trainer(calls, wrong=['H1']),
                  holdout=[('H1', 'LOGIN'), ('H2', 'H2')], out='unused')
    assert rep.swapped and rep.safety['holdout']['overlap_with_training'] == 1 and rep.safety['holdout']['max_drop'] is None
    r = fired_router()
    assert refused(relearn, r, lambda o: 'LOGIN', ['B1'], trainer=trainer(calls), max_drop=0.1, out='unused')
    for bad in (-0.1, 1.5, True, 'x'):
        assert refused(relearn, r, lambda o: 'LOGIN', ['B1'], trainer=trainer(calls), holdout=[('H1', 'LOGIN')],
                       max_drop=bad, out='unused')
    assert refused(relearn, r, lambda o: 'LOGIN', ['B1'], trainer=trainer(calls), holdout=[], out='unused')
    assert refused(relearn, r, lambda o: 'LOGIN', ['B1'], trainer=trainer(calls), holdout=['bad'], out='unused')
    assert r.decider.sha256 == 'old'


# ------------------------------------------------------------------ item 8: card SHA-256 check
def card_folder(tmp, weights='doom-defend', recorded=None):
    folder = Path(tmp) / 'decider'
    folder.mkdir(exist_ok=True)
    shutil.copyfile(WEIGHTS / PRESETS[weights]['weights'], folder / 'weights.npz')
    card = {k: PRESETS['doom-defend'][k] for k in ('actions', 'goal', 'url', 'title', 'model')}
    card.update(name='mine', weights='weights.npz')
    if recorded != 'none':
        card['sha256'] = recorded or PRESETS['doom-defend']['sha256']
    (folder / 'decider.json').write_text(json.dumps(card), encoding='utf8')
    return folder


def test_card_hash_good_card_loads():
    with tempfile.TemporaryDirectory() as tmp:
        d = Decider(str(card_folder(tmp)))
        assert d.sha256 == PRESETS['doom-defend']['sha256']
        assert d.decide(PRESETS['doom-defend']['example']).choice == Decider('doom-defend').decide(
            PRESETS['doom-defend']['example']).choice


def test_card_hash_swapped_weights_are_refused_unless_turned_off():
    with tempfile.TemporaryDirectory() as tmp:
        folder = card_folder(tmp, weights='doom-corridor')   # weights replaced, card still names doom-defend's hash
        try:
            Decider(str(folder))
            raise AssertionError('a weights file that does not match its card must be refused')
        except RuntimeError as e:
            assert 'SHA-256' in str(e)
        try:
            Router(str(folder), TABLE)                     # a router given a folder path checks it too
            raise AssertionError('Router(path) must refuse the same folder')
        except RuntimeError:
            pass
        d = Decider(str(folder), check_sha256=False)     # 0.5.0 behaviour: loads whatever is there
        assert d.sha256 == PRESETS['doom-corridor']['sha256']


def test_card_hash_wrong_record_and_missing_record():
    with tempfile.TemporaryDirectory() as tmp:
        folder = card_folder(tmp, recorded='0' * 64)
        try:
            Decider(str(folder))
            raise AssertionError('a card with a wrong sha256 must be refused')
        except RuntimeError:
            pass
        assert Decider(str(folder), check_sha256=False).sha256 == PRESETS['doom-defend']['sha256']
    with tempfile.TemporaryDirectory() as tmp:
        assert Decider(str(card_folder(tmp, recorded='none'))).sha256 == PRESETS['doom-defend']['sha256']  # as 0.5.0


CASES = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]

if __name__ == '__main__':  # CI runs test files as scripts
    for f in CASES:
        f()
    print(f'relearn safety tests: {len(CASES)} passed')
