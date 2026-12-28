"""Exact interventional Shapley values for small numeric histogram trees.

A leaf is its value times a product of predicates, one per distinct raw field
on the path. By linearity we can explain each leaf separately. Off-path fields
are dummy players and disappear from that leaf's Shapley game.
"""
from math import comb

import numpy as np
import pandas as pd


def _leaf(value, conditions, n_background, contributions):
    fields = list(conditions)
    d = len(fields)
    if not d:
        return
    # The same background row supplies all absent fields, preserving their joint law.
    masks = list(conditions.values())
    game = {}
    for subset in range(1 << d):
        known = np.ones(len(contributions), dtype=bool)
        absent = np.ones(n_background, dtype=bool)
        for j, mask in enumerate(masks):
            if subset & (1 << j):
                known &= mask[n_background:]
            else:
                absent &= mask[:n_background]
        game[subset] = value * absent.mean() * known
    for j, field in enumerate(fields):
        bit = 1 << j
        for subset, payoff in game.items():
            if not subset & bit:
                weight = 1 / (d * comb(d - 1, subset.bit_count()))
                contributions[:, field] += weight * (game[subset | bit] - payoff)


def explain(pipeline, background, x):
    """Explain raw bad log-odds for the fitted M1–M3 boosting pipeline."""
    if not len(background) or not background.columns.equals(x.columns):
        raise ValueError("Expected a nonempty background with the same schema")
    encoded = pipeline[0].transform(pd.concat([background, x], ignore_index=True))
    values = encoded.to_numpy()
    # All flags and one-hot columns for a raw variable move together.
    owner = [x.columns.get_loc(name.split("_")[0]) for name in encoded.columns]
    result = np.zeros(x.shape)

    def walk(nodes, index, path):
        node = nodes[index]
        if node["is_leaf"]:
            _leaf(node["value"], path, len(background), result)
            return
        if node["is_categorical"]:
            raise ValueError("Only numeric splits are supported")
        k = node["feature_idx"]
        column = values[:, k]
        left = np.where(np.isnan(column), bool(node["missing_go_to_left"]),
                        column <= node["num_threshold"])
        field = owner[k]
        for key, mask in (("left", left), ("right", ~left)):
            walk(nodes, node[key], {**path, field: mask & path.get(field, True)})

    # Private node layout is version-pinned. Fail closed on reconstruction errors.
    for tree, in pipeline[-1]._predictors:
        walk(tree.nodes, 0, {})
    base = pipeline.decision_function(background).mean()
    np.testing.assert_allclose(base + result.sum(axis=1), pipeline.decision_function(x),
                               atol=1e-9, rtol=0)
    return base, pd.DataFrame(result, index=x.index, columns=x.columns)
