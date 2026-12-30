"""Pixel-level agreement for aligned binary masks; no file or network access."""
from itertools import combinations

import numpy as np
from skimage.morphology import skeletonize


def _binary(mask):
    a = np.asarray(mask)
    if a.ndim != 2 or not a.size or a.dtype.kind not in 'buif':
        raise ValueError('Expected a non-empty 2-D numeric array.')
    if not (np.isin(a, [0, 1]).all() or np.isin(a, [0, 255]).all()):
        raise ValueError('Use binary masks, not probabilities or class indices.')
    if not a.any():
        raise ValueError('Empty foreground: define a study-specific policy first.')
    return np.ascontiguousarray(a, dtype=bool)


def compare(first, second):
    """Report percentages; area difference is first minus second in percentage points."""
    a, b = _binary(first), _binary(second)
    if a.shape != b.shape:
        raise ValueError('Masks must share a pixel grid.')
    sa, sb = skeletonize(a), skeletonize(b)
    if not sa.any() or not sb.any():
        raise ValueError('Skeleton is empty.')
    p = (sa & b).sum() / sa.sum()
    r = (sb & a).sum() / sb.sum()
    common = int((a & b).sum())
    return {
        'Dice': float(200 * common / (a.sum() + b.sum())),
        'clDice': float(200 * p * r / (p + r)) if p + r else 0.0,
        'Area_diff_pp': float(100 * (a.mean() - b.mean())),
        'Overlap_px': common,
        'First_only_px': int(a.sum()) - common,
        'Second_only_px': int(b.sum()) - common,
    }


def three_readers(model, r1, r2, r3):
    """One eye, one slab. Return separate comparisons, not independent samples."""
    readers = [_binary(x) for x in (r1, r2, r3)]
    pairs = [compare(a, b) for a, b in combinations(readers, 2)]
    vote = np.sum(readers, axis=0) >= 2
    return {
        'reader_pairs': pairs,
        'model_vs_readers': [compare(model, r) for r in readers],
        'model_vs_vote': compare(model, vote) if vote.any() else None,
    }


def per_eye_summary(model, r1, r2, r3):
    """Mean of the three pairwise scores per eye and layer, without pooling pixels."""
    pairs = three_readers(model, r1, r2, r3)
    result = {}
    for group in ('model_vs_readers', 'reader_pairs'):
        result[group] = {
            score: float(np.mean([row[score] for row in pairs[group]]))
            for score in ('Dice', 'clDice')
        }
    result['model_minus_reader_mean_pp'] = float(
        np.mean([row['Area_diff_pp'] for row in pairs['model_vs_readers']])
    )
    return result
