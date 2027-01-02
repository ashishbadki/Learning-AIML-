
import pytest

from src.scientific_computing.matrices.operations import (
    get_matrix_shape,
    add_matrices,
    subtract_matrices,
    scalar_multiply_matrix,
    multiply_matrices,
    transpose_matrix,
    matrix_determinant,
    inverse_matrix,
)


# ==========================================
# 0. MATRIX REPRESENTATION AND VALIDATION
# ==========================================

def test_matrix_shape():
    assert get_matrix_shape([[1, 2, 3], [4, 5, 6]]) == (2, 3)


def test_matrix_shape_square():
    assert get_matrix_shape([[1, 2], [3, 4]]) == (2, 2)


def test_matrix_shape_single_element():
    assert get_matrix_shape([[5]]) == (1, 1)


def test_matrix_shape_empty_matrix():
    with pytest.raises(ValueError):
        get_matrix_shape([])


def test_matrix_shape_empty_row():
    with pytest.raises(ValueError):
        get_matrix_shape([[]])


def test_matrix_shape_unequal_rows():
    with pytest.raises(ValueError):
        get_matrix_shape([[1, 2], [3]])


def test_matrix_shape_non_numeric_elements():
    with pytest.raises(ValueError):
        get_matrix_shape([[1, "hello"], [3, 4]])


# ==========================================
# 1. MATRIX ADDITION
# ==========================================

def test_matrix_addition():
    assert add_matrices(
        [[1, 2], [3, 4]],
        [[5, 6], [7, 8]]
    ) == [[6, 8], [10, 12]]


def test_matrix_addition_negative_numbers():
    assert add_matrices(
        [[-1, 2], [3, -4]],
        [[5, -6], [-7, 8]]
    ) == [[4, -4], [-4, 4]]


def test_matrix_addition_floats():
    result = add_matrices(
        [[1.5, 2.5], [3.5, 4.5]],
        [[0.5, 1.5], [2.5, 3.5]]
    )

    for actual, expected in zip(result, [[2, 4], [6, 8]]):
        assert actual == pytest.approx(expected)


def test_matrix_addition_zero_matrix():
    A = [[1, 2], [3, 4]]

    assert add_matrices(A, [[0, 0], [0, 0]]) == A


def test_matrix_addition_dimension_mismatch():
    with pytest.raises(ValueError):
        add_matrices([[1, 2]], [[1, 2, 3]])


def test_matrix_addition_single_element():
    assert add_matrices([[5]], [[3]]) == [[8]]


# ==========================================
# 2. MATRIX SUBTRACTION
# ==========================================

def test_matrix_subtraction():
    assert subtract_matrices(
        [[8, 6], [4, 2]],
        [[3, 2], [1, 1]]
    ) == [[5, 4], [3, 1]]


def test_matrix_subtraction_negative_numbers():
    assert subtract_matrices(
        [[-5, 2], [3, -8]],
        [[-2, -4], [1, -3]]
    ) == [[-3, 6], [2, -5]]


def test_matrix_subtraction_floats():
    result = subtract_matrices(
        [[5.5, 7.5], [9.5, 11.5]],
        [[2.5, 3.5], [4.5, 5.5]]
    )

    for actual, expected in zip(result, [[3, 4], [5, 6]]):
        assert actual == pytest.approx(expected)


def test_matrix_subtraction_same_matrix():
    A = [[1, 2], [3, 4]]

    assert subtract_matrices(A, A) == [[0, 0], [0, 0]]


def test_matrix_subtraction_dimension_mismatch():
    with pytest.raises(ValueError):
        subtract_matrices([[1, 2]], [[1, 2], [3, 4]])


def test_matrix_subtraction_single_element():
    assert subtract_matrices([[10]], [[4]]) == [[6]]


# ==========================================
# 3. SCALAR MULTIPLICATION
# ==========================================

def test_scalar_multiplication():
    assert scalar_multiply_matrix(
        [[1, 2], [3, 4]], 3
    ) == [[3, 6], [9, 12]]


def test_scalar_multiplication_zero():
    assert scalar_multiply_matrix(
        [[1, 2], [3, 4]], 0
    ) == [[0, 0], [0, 0]]


def test_scalar_multiplication_negative():
    assert scalar_multiply_matrix(
        [[1, -2], [3, -4]], -2
    ) == [[-2, 4], [-6, 8]]


def test_scalar_multiplication_float():
    result = scalar_multiply_matrix(
        [[2, 4], [6, 8]], 0.5
    )

    for actual, expected in zip(result, [[1, 2], [3, 4]]):
        assert actual == pytest.approx(expected)


def test_scalar_multiplication_single_element():
    assert scalar_multiply_matrix([[5]], 4) == [[20]]


def test_scalar_multiplication_input_unchanged():
    A = [[1, 2], [3, 4]]

    scalar_multiply_matrix(A, 2)

    assert A == [[1, 2], [3, 4]]


# ==========================================
# 4. MATRIX MULTIPLICATION
# ==========================================

def test_matrix_multiplication():
    assert multiply_matrices(
        [[1, 2], [3, 4]],
        [[5, 6], [7, 8]]
    ) == [[19, 22], [43, 50]]


def test_matrix_multiplication_rectangular():
    assert multiply_matrices(
        [[1, 2, 3], [4, 5, 6]],
        [[7, 8], [9, 10], [11, 12]]
    ) == [[58, 64], [139, 154]]


def test_matrix_multiplication_identity():
    A = [[1, 2], [3, 4]]

    assert multiply_matrices(
        A, [[1, 0], [0, 1]]
    ) == A


def test_matrix_multiplication_zero_matrix():
    assert multiply_matrices(
        [[1, 2], [3, 4]],
        [[0, 0], [0, 0]]
    ) == [[0, 0], [0, 0]]


def test_matrix_multiplication_dimension_mismatch():
    with pytest.raises(ValueError):
        multiply_matrices(
            [[1, 2], [3, 4]],
            [[1, 2], [3, 4], [5, 6]]
        )


def test_matrix_multiplication_single_element():
    assert multiply_matrices([[3]], [[4]]) == [[12]]


def test_matrix_multiplication_input_unchanged():
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]

    multiply_matrices(A, B)

    assert A == [[1, 2], [3, 4]]
    assert B == [[5, 6], [7, 8]]


# ==========================================
# 5. MATRIX TRANSPOSE
# ==========================================

def test_matrix_transpose():
    assert transpose_matrix(
        [[1, 2, 3], [4, 5, 6]]
    ) == [[1, 4], [2, 5], [3, 6]]


def test_matrix_transpose_square():
    assert transpose_matrix(
        [[1, 2], [3, 4]]
    ) == [[1, 3], [2, 4]]


def test_matrix_transpose_single_element():
    assert transpose_matrix([[5]]) == [[5]]


def test_matrix_transpose_single_row():
    assert transpose_matrix([[1, 2, 3]]) == [[1], [2], [3]]


def test_matrix_transpose_single_column():
    assert transpose_matrix([[1], [2], [3]]) == [[1, 2, 3]]


def test_matrix_transpose_twice():
    A = [[1, 2, 3], [4, 5, 6]]

    assert transpose_matrix(transpose_matrix(A)) == A


# ==========================================
# 6. MATRIX DETERMINANT
# ==========================================

def test_matrix_determinant_2x2():
    assert matrix_determinant([[1, 2], [3, 4]]) == pytest.approx(-2)


def test_matrix_determinant_3x3():
    A = [[1, 2, 3], [0, 1, 4], [5, 6, 0]]

    assert matrix_determinant(A) == pytest.approx(1)


def test_matrix_determinant_identity():
    assert matrix_determinant([[1, 0], [0, 1]]) == pytest.approx(1)


def test_matrix_determinant_zero_matrix():
    assert matrix_determinant([[0, 0], [0, 0]]) == pytest.approx(0)


def test_matrix_determinant_singular():
    assert matrix_determinant([[1, 2], [2, 4]]) == pytest.approx(0)


def test_matrix_determinant_single_element():
    assert matrix_determinant([[5]]) == pytest.approx(5)


def test_matrix_determinant_non_square():
    with pytest.raises(ValueError):
        matrix_determinant([[1, 2, 3], [4, 5, 6]])


def test_matrix_determinant_negative_values():
    assert matrix_determinant([[-1, 2], [3, 4]]) == pytest.approx(-10)


# ==========================================
# 7. MATRIX INVERSE
# ==========================================

def test_matrix_inverse_2x2():
    result = inverse_matrix([[4, 7], [2, 6]])
    expected = [[0.6, -0.7], [-0.2, 0.4]]

    for actual, expected_row in zip(result, expected):
        assert actual == pytest.approx(expected_row)


def test_matrix_inverse_identity():
    result = inverse_matrix([[1, 0], [0, 1]])

    for actual, expected in zip(result, [[1, 0], [0, 1]]):
        assert actual == pytest.approx(expected)


def test_matrix_inverse_3x3():
    result = inverse_matrix([
        [1, 0, 0],
        [0, 2, 0],
        [0, 0, 4]
    ])

    expected = [
        [1, 0, 0],
        [0, 0.5, 0],
        [0, 0, 0.25]
    ]

    for actual, expected_row in zip(result, expected):
        assert actual == pytest.approx(expected_row)


def test_matrix_inverse_singular():
    with pytest.raises(ValueError):
        inverse_matrix([[1, 2], [2, 4]])


def test_matrix_inverse_non_square():
    with pytest.raises(ValueError):
        inverse_matrix([[1, 2, 3], [4, 5, 6]])


def test_matrix_inverse_product_is_identity():
    A = [[4, 7], [2, 6]]

    result = multiply_matrices(A, inverse_matrix(A))
    expected = [[1, 0], [0, 1]]

    for actual, expected_row in zip(result, expected):
        assert actual == pytest.approx(expected_row)
