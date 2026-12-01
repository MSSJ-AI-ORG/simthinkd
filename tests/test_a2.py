"""Offline regression cases for the optional speech inputs and route."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from simthinkd import Decider, Router, RuleFirst, build_request, fit
from simthinkd.embeddings import EmbeddingUnavailable, LocalE5
from simthinkd.policy import encode

ACTIONS = {'go': 'start', 'stop': 'end'}
REQUEST = build_request('background sound', ACTIONS, 'select')


def vectors(texts):
    rows = np.zeros((len(texts), 384), np.float32)
    for i, t in enumerate(texts):
        rows[i, 0] = 3
        rows[i, 1 if t.startswith('go:') else 2] = 4
    return rows


def test_a0_bytes_from_4970d79():
    x = encode(REQUEST)[0]
    assert hashlib.sha256(x.tobytes()).hexdigest() == 'c2187392a643d375198f473494a1b3abf7f7c1ee02a78cc25fc27e221a2f0f84'
    assert encode(REQUEST, embedding_provider=None)[0].tobytes() == x.tobytes()
    changed = build_request('different sound', ACTIONS, 'select')
    assert encode(changed)[0].tobytes() != x.tobytes()


def test_a2_normalized_sentence_candidate_and_product():
    def provider(texts):
        assert texts == ['background sound', 'go: start', 'stop: end']
        return vectors(texts)
    x, groups, rows, operations = encode(REQUEST, embedding_provider=provider, require_embeddings=True)
    base = encode(REQUEST)[0]
    assert x.shape == (2, base.shape[1] + 1152) and x.dtype == np.float32
    assert x[:, :base.shape[1]].tobytes() == base.tobytes()
    expected = vectors(['background sound', 'go: start', 'stop: end']) / 5
    for i, candidate in enumerate(expected[1:]):
        np.testing.assert_array_equal(x[i, -1152:], np.r_[expected[0], candidate, expected[0] * candidate])
    assert not np.array_equal(x[0, -768:], x[1, -768:])


@pytest.mark.parametrize('fault', ['timeout', 'shape', 'nan', 'zero'])
def test_bad_provider_returns_whole_a0_request(fault):
    def broken(texts):
        if fault == 'timeout':
            raise TimeoutError
        values = vectors(texts)
        if fault == 'shape':
            return values[:-1]
        values[-1, :] = np.nan if fault == 'nan' else 0
        return values
    assert encode(REQUEST, embedding_provider=broken)[0].tobytes() == encode(REQUEST)[0].tobytes()
    with pytest.raises(EmbeddingUnavailable):
        encode(REQUEST, embedding_provider=broken, require_embeddings=True)


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp('paired')
    examples = [('background sound', 'ignore'), ('go start', 'go'), ('stop end', 'stop')] * 40
    fit(examples, ACTIONS, out=folder, embedding_provider=vectors, ignore_enabled=True, steps=60, quiet=True)
    return folder


def test_prediction_uses_matching_weights_and_temperature(trained):
    def flaky(texts):
        if texts[0] == 'stop end':
            raise TimeoutError
        return vectors(texts)
    paired = Decider(trained, embedding_provider=flaky)
    base = Decider(trained)
    good, down = (paired.request(t) for t in ('go start', 'stop end'))
    from simthinkd.core import answer_from
    a2 = paired.policy.a2
    expected = answer_from(a2.decode(encode(good, embedding_provider=vectors), a2.scores))
    assert paired.predict(good) == expected and expected != base.predict(good)
    assert paired.predict(down) == base.predict(down)
    base_batch = base.predict_batch([down])[0]
    a2_batch = answer_from(a2.decode(encode(good, embedding_provider=vectors),
                                      lambda x: a2.scores_batch([x])[0]))
    assert paired.predict_batch([down, good]) == [base_batch, a2_batch]
    assert [r['answers'] for r in paired.ask_batch([good, down])] == [a2_batch, base_batch]


def test_ignore_learned_and_guards_keep_precedence(trained):
    d = Decider(trained, embedding_provider=vectors)
    # Plant a conflicting executable skill. It must never run on a non-command.
    r = Router(d, {'go': 'START', 'ignore': 'WRONG'}, tau=.9)
    route = r.route('background sound')
    assert route.kind == 'ignore' and route.action is None and not route.handoff
    assert str(route).startswith('IGNORE') and r.take_handed_over() == []
    assert r.route('go start').action == 'START'
    r.expect('go')
    assert r.route('background sound').reason == 'no_progress'
    assert r.take_handed_over() == ['background sound']
    assert r.route('stop end').reason == 'unknown_state'
    assert RuleFirst([(lambda _: True, 'FIXED')], r.route).route('background sound').action == 'FIXED'
    low = SimpleNamespace(ignore_enabled=True, decide=lambda _: SimpleNamespace(
        choice='ignore', confidence=.89, probabilities={'ignore': .89}))
    assert Router(low, {'go': 'START'}).route('noise').reason == 'low_confidence'


def test_disabled_ignore_is_refused_even_if_offered(tmp_path):
    for actions in (ACTIONS, dict(ACTIONS, ignore='not a command')):
        with pytest.raises(ValueError, match='ignore_enabled'):
            fit([('background sound', 'ignore')], actions, out=tmp_path)
    with pytest.raises(ValueError, match='timeout'):
        LocalE5(timeout=0)


def test_eight_actions_can_still_learn_ignore(tmp_path):
    actions = {f'cmd{i}': str(i) for i in range(8)}
    examples = [('background sound', 'ignore'), ('use seven', 'cmd7')] * 50
    d = fit(examples, actions, ignore_enabled=True, out=tmp_path, quiet=True, steps=150)
    assert d.decide('background sound').choice == 'ignore'
    assert d.decide('use seven').choice == 'cmd7'
    with pytest.raises(ValueError):
        build_request('noise', dict(actions, ignore='not a command'), '')


def test_http_contract_and_socket_timeout(monkeypatch):
    import io
    import json
    import threading
    from simthinkd import embeddings

    calls = []

    class Connection:
        def __init__(self, host, port, timeout):
            calls.append((host, port, timeout))

        def connect(self):
            self.released = threading.Event()
            self.sock = SimpleNamespace(shutdown=lambda _: self.released.set())

        def request(self, method, path, payload, headers):
            assert (method, path, headers['Content-Type']) == ('POST', '/embed', 'application/json')
            self.texts = json.loads(payload)['texts']

        def getresponse(self):
            if self.texts[0] == 'slow':
                assert self.released.wait(1), 'deadline did not interrupt the response'
            if self.texts[0] == 'down':
                raise TimeoutError
            stream = io.BytesIO(json.dumps({'vectors': vectors(self.texts).tolist()}).encode())
            stream.status = 200
            return stream

        def close(self):
            calls.append('closed')

    monkeypatch.setattr(embeddings, 'HTTPConnection', Connection)
    local = LocalE5()
    assert encode(REQUEST, embedding_provider=local)[0].tobytes() == encode(REQUEST, embedding_provider=vectors)[0].tobytes()
    down = build_request('down', ACTIONS, 'select')
    assert encode(down, embedding_provider=local)[0].tobytes() == encode(down)[0].tobytes()
    assert calls == [('127.0.0.1', 8765, .8), 'closed'] * 2
    slow = build_request('slow', ACTIONS, 'select')
    with pytest.raises(EmbeddingUnavailable) as failure:
        encode(slow, embedding_provider=LocalE5(.03), require_embeddings=True)
    assert isinstance(failure.value.__cause__, TimeoutError)
