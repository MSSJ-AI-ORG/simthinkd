# Relearning safely (0.6.0.dev0)

`relearn` retrains the decider and swaps it into a running router. In 0.5.0 three things could go wrong without anyone
noticing. This page explains the guards added for them, and a fourth guard for loading a decider from a folder.

All relearn guards are **off by default**. A call without them works exactly as in 0.5.0 and writes the same log line.
The folder check (section 4) is **on by default**; it only refuses a decider whose weights file does not match its card.

## 1. Old examples are kept for you (`archive=`)

The problem: relearning starts training from scratch. The new decider only knows the old examples if you pass them in
`base_examples`. Forget them once and the decider forgets what it knew.

The guard: give a folder.

```python
report = relearn(router, teacher, observations, archive='models/relearn_archive', out='models/router_v3')
```

- Each relearn writes its full training set into the folder as `examples_0001.jsonl`, `examples_0002.jsonl`, and so on.
  One line per example: `{"sentence": ..., "label": ...}`. Old files are never overwritten.
- `current.json` points at the set the router's decider learned, with its SHA-256 and the decider's SHA-256.
- The next relearn reads that set first and adds the new teacher labels. You do not need to pass `base_examples`.
  If you do pass them, only pairs that are not already in the archive are added.
- If `current.json` belongs to a different decider than the one in the router, relearn refuses (use another folder).
  If an archived file was changed by hand, its SHA-256 no longer matches and relearn refuses.
- If the comparison in section 3 keeps the old decider, the candidate set is written as `rejected_NNNN.jsonl` and
  `current.json` does not move. The teacher's labels are not lost.

## 2. New labels need a real description (`descriptions=`, `placeholder=`)

The problem: a decider reads a short description of each label. A label the teacher invents gets the text
`State LABEL.`, which says nothing.

The guard:

```python
relearn(..., descriptions={'PROFILE': 'Profile form with a submit button.'}, placeholder='refuse')
```

- `descriptions` gives the text for labels that have none (or only the placeholder).
- `placeholder='allow'` (default): as 0.5.0, the placeholder is used silently.
- `placeholder='warn'`: the placeholder is used and a Python warning names the labels.
- `placeholder='refuse'`: relearn stops with an error before any training, and nothing changes.

## 3. Compare before swapping (`holdout=`, `max_drop=`)

The problem: the new decider replaced the old one at once, even if it was worse on cases the old one handled.

The guard: keep some labelled shots out of training, and give the largest drop you accept.

```python
report = relearn(..., holdout=[(observation, 'LOGIN'), ...], max_drop=0.05)
if not report.swapped:
    print('kept the old decider', report.safety['holdout'])
```

- Both deciders answer the same holdout shots (observations go through the router's adapter). Accuracy = share of
  shots where the answer equals the label.
- If the new accuracy is lower than the old by **more than** `max_drop`, the old decider stays. The skills do not
  change, the monitor is not reset (the trigger stays pending), and `report.swapped` is `False`. This is a normal
  result, not an error, so it is written to the log.
- `holdout` without `max_drop` only measures and reports. `max_drop` without `holdout` is refused.
- `report.safety['holdout']['overlap_with_training']` counts holdout shots whose sentence is also in the training
  set. Keep it at 0; shots used for training make the comparison too kind.
- The old decider may know fewer labels than the new one. That is part of the comparison: choose holdout shots that
  both should know if you want a fair test of forgetting.

## 4. A decider folder must match its card (`Decider(path, check_sha256=True)`)

The problem: a shipped decider checks its weights file against a recorded SHA-256. A decider loaded from your own
folder did not, although its card (`decider.json`, written by `simthinkd.fit`) records one. A replaced or damaged
weights file loaded without a word.

The guard: loading a folder now compares the weights file with the `sha256` in its card and refuses a mismatch
(`RuntimeError`). `Router('path/to/folder', skills)` checks the same way.

- `Decider(path, check_sha256=False)` loads as 0.5.0 did.
- A card without a `sha256` field still loads unchecked, as before.
- If you retrain into the same folder, `fit` writes a new card with the new hash, so normal use is not affected.

## Log line

Without any relearn guard the log line is the 0.5.0 line (`schema: simthinkd-relearn/1`). With any guard it is
`simthinkd-relearn/2` and adds `swapped` and `safety` (placeholder labels, archive file names, holdout numbers).

## Limits

- The comparison uses the holdout you pass. Few shots give a rough answer; the guard cannot tell you how many you need.
- The archive stores sentences and labels only (the form `relearn` itself uses), not measures.
- The teacher is still not checked. Wrong teacher labels become wrong training data, and also enter the archive.

Tests: `tests/test_relearn_safety.py` (archive, placeholder refuse/warn/describe, a worse decider not swapped, changed
weights and wrong card hash refused, both switched off behave as 0.5.0).
