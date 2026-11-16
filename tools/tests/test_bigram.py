import numpy as np
import pytest

from bigram import fit_counts, validation_loss


def test_count_matrix_and_add_one_validation_loss() -> None:
    train = np.asarray([0, 1, 0, 1, 2], dtype=np.int64)
    counts = fit_counts(train, vocab_size=3)
    assert counts[0, 1] == 2
    assert counts[1, 0] == 1
    assert counts[1, 2] == 1
    val = np.asarray([2, 1], dtype=np.int64)
    loss = validation_loss(train, val, vocab_size=3)
    expected = np.log(3.0)
    assert loss == pytest.approx(expected)
