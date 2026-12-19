import numpy as np

from fuse_predictions_wbf import fuse


def test_source_aware_consensus_ignores_duplicate_vote():
    boxes = np.asarray(
        [
            [0.1, 0.1, 0.5, 0.5],
            [0.1, 0.1, 0.5, 0.5],
            [0.1, 0.1, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    scores = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    classes = np.zeros(3, dtype=np.int64)
    sources = np.asarray([0, 0, 1], dtype=np.int64)
    rows = fuse(
        boxes, scores, classes, 0.5, 2, "mean-all", 2.0, 0.5,
        sources, np.ones(2),
    )
    assert len(rows) == 1
    assert np.isclose(rows[0][0], 0.8)


def test_source_aware_consensus_penalizes_absent_source():
    boxes = np.asarray([[0.1, 0.1, 0.5, 0.5]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    classes = np.zeros(1, dtype=np.int64)
    rows = fuse(
        boxes, scores, classes, 0.5, 2, "mean-all", 2.0, 0.5,
        np.asarray([0]), np.ones(2),
    )
    assert np.isclose(rows[0][0], 0.45)


def test_source_weights_affect_score_and_coordinates():
    boxes = np.asarray(
        [[0.0, 0.0, 0.4, 0.4], [0.2, 0.2, 0.6, 0.6]], dtype=np.float32
    )
    scores = np.asarray([0.9, 0.7], dtype=np.float32)
    classes = np.zeros(2, dtype=np.int64)
    rows = fuse(
        boxes, scores, classes, 0.1, 2, "mean-all", 1.0, 0.5,
        np.asarray([0, 1]), np.asarray([3.0, 1.0]),
    )
    score, _, fused_box = rows[0]
    assert np.isclose(score, 0.85)
    expected = np.average(boxes, axis=0, weights=np.asarray([2.7, 0.7]))
    assert np.allclose(fused_box, expected)
