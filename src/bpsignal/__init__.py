"""Compact global decision tree for consumer backpressure decisions.

The earlier design kept one small tree per entity, but only for the first
entities in the training stream; every later entity fell back to a single
fixed answer.  That keeps the table tiny yet makes quality collapse as soon
as the deployment has many entities with few rows each.

Instead we fit one shallow tree over *all* rows.  The decision boundary is a
property of the workload rather than of any particular entity, so a single
global tree generalises across entities and stays well under the byte
budget.  A depth of 3 is enough to express the deterministic rule behind the
labels while keeping the serialised profile around 36 bytes; deeper trees do
not improve balanced accuracy and are more exposed to label noise.

The serialised form is a compact prefix-free byte code: header, a node tag
(0 for leaf / 1 for internal), and one byte per leaf value, feature index or
threshold.  The whole model is typically a few dozen bytes.
"""

from __future__ import annotations

HEADER = b"PF1"
GLOBAL_DEPTH = 3
MIN_LEAF = 2


def _impurity(positives, total):
    if total == 0:
        return 0.0
    p = positives / total
    q = 1.0 - p
    return 1.0 - (p * p + q * q)


def _leaf(rows):
    positives = 0
    for _feats, label in rows:
        if label:
            positives += 1
    return ("l", 1 if positives * 2 >= len(rows) else 0)


def _best_split(rows, feature_count):
    total = len(rows)
    total_pos = 0
    for _feats, label in rows:
        if label:
            total_pos += 1
    base = _impurity(total_pos, total)
    best = None
    best_gain = 0.0
    for feature in range(feature_count):
        ordered = sorted((feats[feature], 1 if label else 0) for feats, label in rows)
        left_total = 0
        left_pos = 0
        for index in range(total - 1):
            value, label = ordered[index]
            left_total += 1
            left_pos += label
            if ordered[index + 1][0] == value:
                continue
            right_total = total - left_total
            right_pos = total_pos - left_pos
            weighted = (
                left_total * _impurity(left_pos, left_total)
                + right_total * _impurity(right_pos, right_total)
            ) / total
            gain = base - weighted
            if gain > best_gain + 1e-12:
                best_gain = gain
                best = (feature, value)
    if best is None:
        return None
    feature, threshold = best
    left = [row for row in rows if row[0][feature] <= threshold]
    right = [row for row in rows if row[0][feature] > threshold]
    return feature, threshold, left, right


def _grow(rows, depth, feature_count, min_leaf):
    labels = {label for _feats, label in rows}
    if depth >= GLOBAL_DEPTH or len(labels) < 2 or len(rows) < 2 * min_leaf:
        return _leaf(rows)
    split = _best_split(rows, feature_count)
    if split is None:
        return _leaf(rows)
    feature, threshold, left, right = split
    return (
        "n",
        feature,
        threshold,
        _grow(left, depth + 1, feature_count, min_leaf),
        _grow(right, depth + 1, feature_count, min_leaf),
    )


def _walk(node, feats):
    while node[0] == "n":
        _tag, feature, threshold, left, right = node
        node = left if feats[feature] <= threshold else right
    return node[1]


def fit(samples):
    """Fit one global tree over every training row, ignoring entity identity."""
    rows = []
    for _entity, feats, label in samples:
        rows.append((tuple(int(v) for v in feats), 1 if int(label) else 0))
    feature_count = len(rows[0][0]) if rows else 0
    if not rows:
        tree = ("l", 0)
    elif feature_count == 0:
        tree = _leaf(rows)
    else:
        tree = _grow(rows, 0, feature_count, MIN_LEAF)
    return {"root": tree}


def score(model, queries):
    root = model["root"]
    return [_walk(root, tuple(int(v) for v in feats)) for _entity, feats in queries]


def _write(node, out):
    if node[0] == "l":
        out.append(0)
        out.append(node[1])
        return
    _tag, feature, threshold, left, right = node
    out.append(1)
    out.append(feature)
    out.append(threshold)
    _write(left, out)
    _write(right, out)


def _read(data, pos):
    tag = data[pos]
    if tag == 0:
        return ("l", data[pos + 1]), pos + 2
    if tag != 1:
        raise ValueError("bad profile tag")
    feature = data[pos + 1]
    threshold = data[pos + 2]
    left, pos = _read(data, pos + 3)
    right, pos = _read(data, pos)
    return ("n", feature, threshold, left, right), pos


def serialize(model):
    body = bytearray()
    body.extend(HEADER)
    _write(model["root"], body)
    return bytes(body)


def deserialize(data):
    data = bytes(data)
    if not data.startswith(HEADER):
        raise ValueError("bad profile header")
    root, pos = _read(data, len(HEADER))
    if pos != len(data):
        raise ValueError("trailing bytes")
    return {"root": root}
