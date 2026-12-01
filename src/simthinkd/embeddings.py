"""Optional sentence vectors from a local multilingual-e5-small service."""
import json
import math
import socket
import threading
import time
from typing import Protocol
from http.client import HTTPConnection

import numpy as np

WIDTH = 384


class EmbeddingProvider(Protocol):
    def __call__(self, texts: list[str]):
        """Return one 384-dimensional vector per text, in request order."""
        ...


class LocalE5:
    """Client for embedd.py, which caches up to 5,000 texts at the service."""
    def __init__(self, timeout=0.8):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be positive and finite')
        self.timeout = timeout

    def __call__(self, texts):
        conn = HTTPConnection('127.0.0.1', 8765, timeout=self.timeout)
        deadline = time.monotonic() + self.timeout
        timer = None
        try:
            conn.connect()
            # A socket timeout alone resets after every successful read. A slowly
            # streaming response must also yield control to the A0 ranker.
            sock = conn.sock

            def stop_reading():
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # already closed by the HTTP client

            timer = threading.Timer(max(0., deadline - time.monotonic()), stop_reading)
            timer.daemon = True
            timer.start()
            conn.request('POST', '/embed', json.dumps({'texts': texts}).encode(),
                         {'Content-Type': 'application/json'})
            response = conn.getresponse()
            if response.status != 200:
                raise OSError(f'local embedding service returned HTTP {response.status}')
            vectors = json.load(response)['vectors']
            if time.monotonic() >= deadline:
                raise TimeoutError('local embedding request exceeded its deadline')
            return vectors
        finally:
            if timer is not None:
                timer.cancel()
            conn.close()


class EmbeddingUnavailable(ValueError):
    """The provider could not produce a usable vector for every input."""


def embedding_rows(body, operations, groups, provider):
    page = body['state'].get('page', {})
    sentence = str(page.get('text', '')) if isinstance(page, dict) else str(page)
    criteria = body['questions']['operation']['criteria']
    texts = [sentence]
    for op in operations:
        criterion = criteria[op]
        description = criterion.get('description', '') if isinstance(criterion, dict) else criterion
        texts.append(f'{op}: {description}')
    unique = list(dict.fromkeys(texts))
    try:
        vectors = np.asarray(provider(unique), dtype=np.float32)
        if vectors.shape != (len(unique), WIDTH) or not np.isfinite(vectors).all():
            raise ValueError('invalid embedding shape or value')
        norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError('empty embedding')
        by_text = dict(zip(unique, (vectors / norms).astype(np.float32)))
    except Exception as exc:
        raise EmbeddingUnavailable('sentence embeddings unavailable') from exc
    candidates = np.stack([by_text[t] for t in texts[1:]])[groups]
    utterance = np.broadcast_to(by_text[sentence], candidates.shape)
    return np.concatenate([utterance, candidates, utterance * candidates], axis=1)
