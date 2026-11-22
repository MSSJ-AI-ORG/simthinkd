# Hybrid decider: a forest for the numbers, SimThink D for the decision (0.6.0.dev0)

Some jobs come as a table of numbers: a speed, a count, a measured shake. A random forest is very good at such
tables. SimThink D is good at other things: it reads a sentence, it takes a set of choices that can change from call
to call, it answers several questions at once, it says how sure it is, it hands a case over when it is unsure, and it
can be retrained in a running system.

The hybrid decider puts the two together. The forest reads the numbers. Its probability for each choice is passed to
SimThink D as extra numbers named `forest_p_<choice>`. SimThink D makes the decision with everything it already had.

It is **off by default**. Nothing changes unless you import `simthinkd.forest_head` and use it. `Decider` itself was
not changed, and a decider folder without a forest loads and answers exactly as before.

It needs scikit-learn (`pip install scikit-learn`) next to the usual training extras.

## When to use it

Use it when:

- the situation has numbers that decide a lot, and a forest alone already does well on them, **and**
- you also need what the decider adds: confidence you can act on (hand over the unsure cases), several questions in
  one call, a sentence as input, or relearning.

Do not use it when:

- the input is only a sentence (there is nothing for the forest to read), or
- a forest alone is all you need (then use the forest; the hybrid costs a forest call plus a decider call).

Measure before you switch: compare the hybrid with the forest alone on the same folds, for accuracy and for how
many cases it can handle on its own at the accuracy you need.

## How it avoids fooling itself

A forest has seen its own training rows. If the decider learned from the forest's answers on those rows, it would see
a forest that is almost always right and learn to trust it far too much.

So, for each training row, the forest's answer comes only from the trees that did **not** see that row. A random forest
trains every tree on a random sample of the rows; the rows left out of a tree's sample are its "out-of-bag" rows. The
out-of-bag answer of a row is the average over the trees that left it out. With 300 trees each row is left out by
about 110 of them.

Rows the forest never trained on (validation, calibration, extra synthetic rows, new cases at decision time) get the
whole forest's answer, which is honest for them.

## Train

```python
from simthinkd.forest_head import fit_hybrid

decider = fit_hybrid(rows, 'models/belt_hybrid', forest_params={'max_depth': 6}, forest_seed=7, steps=600,
                     card={'name': 'belt', 'actions': actions, 'goal': goal})
```

`rows` are the same protocol rows `simthinkd.train.fit_rows` takes; their `state.measures` hold the numbers.

Which rows train the forest:

- Rows with a `forest_id`. Rows that share one `forest_id` count as one forest example. Use this when a real case is
  repeated several times in the decider's training to give it more weight: the forest should see it once.
- If no row has a `forest_id`: every row of the train split, each on its own.

Rows without a `forest_id` (for example synthetic rows added only for the decider) are not used to train the forest.
The forest sees its examples in the order they first appear in `rows`; a forest's bootstrap draws depend on that
order, so the same rows in the same order (and the same settings and seed) give the same forest as a plain
`RandomForestClassifier` fitted on them.

The folder holds the decider (`weights.npz`, `decider.json`) and the forest (`forest/forest.pkl`, `forest/forest.json`).
`decider.json` gets a `hybrid` entry: the forest's folder, its SHA-256, the numbers it reads and how many examples
trained it.

## Decide

```python
from simthinkd.forest_head import HybridDecider

hd = HybridDecider('models/belt_hybrid')
print(hd.decide('part on belt | surface clean', measures={'speed': 3.6, 'heat': 0.2}))
```

`decide`, `request`, `predict`, `predict_batch`, `ask` and `ask_batch` work as on `Decider`. The forest needs the
numbers it was trained on; a call without them is refused.

## Files are checked

`forest.json` records the SHA-256 of `forest.pkl`, the same way `decider.json` records the SHA-256 of the weights.
Loading checks both before using them and refuses a mismatch (`RuntimeError`). `check_sha256=False` loads anyway.

`forest.pkl` is a Python pickle. Load only forests you made or trust; the hash check runs before the file is
unpickled.

## The forest on its own

```python
from simthinkd.forest_head import ForestHead

head = ForestHead(['PASS', 'SLOW', 'STOP'], ['speed', 'heat'], params={'min_samples_leaf': 3}, seed=7)
oob = head.fit(rows, labels)        # out-of-bag probabilities of the training rows
head.predict_proba(new_rows)        # whole-forest probabilities
head.measures(oob[0])               # {'forest_p_PASS': ..., 'forest_p_SLOW': ..., 'forest_p_STOP': ...}
head.save('models/forest'); ForestHead.load('models/forest')
```

A choice that never appears in the training labels gets probability 0. A training row that every tree happened to
see gets the label shares of the training rows instead (practically never with 300 trees; `head.oob_counts` shows how
many trees left each row out).

## Tests

`tests/test_forest_head.py`: the 100 reference cases answer as before with the module imported; the out-of-bag
answer of every row is recomputed from exactly the trees that left it out and matches scikit-learn's own; on random
labels the out-of-bag answers do not memorise the rows while the whole forest does; save and load give the same
answers; a changed forest file or a wrong recorded hash is refused; and a hybrid decider trains, decides, reloads with
the same answers and refuses a changed forest.
