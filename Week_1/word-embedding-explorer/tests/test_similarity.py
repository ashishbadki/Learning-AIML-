import pytest

from src.similarity import cosine_similarity


def test_identical_vectors():

    a = [1, 2, 3]

    assert cosine_similarity(a, a) == pytest.approx(1.0)


def test_same_direction_vectors():

    a = [1, 2]

    b = [2, 4]

    assert cosine_similarity(a, b) == pytest.approx(1.0)


def test_orthogonal_vectors():

    a = [1, 0]

    b = [0, 1]

    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_opposite_vectors():

    a = [1, 0]

    b = [-1, 0]

    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_zero_vector():

    with pytest.raises(ValueError):

        cosine_similarity([0, 0], [1, 2])