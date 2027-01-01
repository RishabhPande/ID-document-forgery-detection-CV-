"""Evaluation must not quietly score part of the inputs."""
import pytest

from doc_forgery import (CardGenerator, evaluate_image_level,
                         evaluate_region_level, forgery_heatmap)
from doc_forgery.image import zeros


def _docs():
    return CardGenerator(seed=3).dataset(4)


@pytest.mark.parametrize("n", [2, 6])
def test_image_level_needs_one_score_per_document(n):
    with pytest.raises(ValueError, match="4 documents but %d scores" % n):
        evaluate_image_level(_docs(), [0.5] * n)


def test_region_level_needs_one_heatmap_per_document():
    docs = _docs()
    heats = [forgery_heatmap(d.image) for d in docs]
    assert evaluate_region_level(docs, heats).n > 0
    with pytest.raises(ValueError, match="4 documents but 2 heatmaps"):
        evaluate_region_level(docs, heats[:2])


def test_region_level_rejects_a_heatmap_of_another_size():
    docs = _docs()
    big = zeros(docs[0].image.width + 16, docs[0].image.height)
    with pytest.raises(ValueError, match="but its document is"):
        evaluate_region_level(docs, [big] * len(docs))
