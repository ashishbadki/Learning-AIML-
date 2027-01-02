import pytest
from src.scientific_computing.vectors.operations import add_vectors, vector_division
from src.scientific_computing.vectors.operations import subtract_vectors
from src.scientific_computing.vectors.operations import scalar_multiply_vector
from src.scientific_computing.vectors.operations import dot_product_vector
from src.scientific_computing.vectors.operations import magnitude_vector
from src.scientific_computing.vectors.operations import vector_normalization
from src.scientific_computing.vectors.operations import cross_product_vector
from src.scientific_computing.vectors.operations import vector_division

def test_add_vectors():
    a = [1, 2, 3]
    b = [4, 5, 6]
    expected_result = [5, 7, 9]
    assert add_vectors(a, b) == expected_result

def test_add_vectors_different_lengths():
    a = [1, 2, 3]
    b = [4, 5]
    try:
        add_vectors(a, b)
    except ValueError as e:
        assert str(e) == "Vectors must be of the same length."
    else:
        assert False, "Expected ValueError for vectors of different lengths"

def test_add_vectors_empty():
    a = []
    b = []
    expected_result = []
    assert add_vectors(a, b) == expected_result

def test_add_vectors_negative_numbers():
    a = [-1, -2, -3]
    b = [-4, -5, -6]
    expected_result = [-5, -7, -9]
    assert add_vectors(a, b) == expected_result

def test_add_vectors_with_floats():
    a = [1.5, 2.5, 3.5]
    b = [4.5, 5.5, 6.5]
    expected_result = [6.0, 8.0, 10.0]
    assert add_vectors(a, b) == expected_result

def test_add_vectors_with_mixed_types():
    a = [1, 2.5, 3.55555555]
    b = [4.5, 5, 0]
    expected_result = [5.5, 7.5, 3.55555555]
    assert add_vectors(a, b) == expected_result

def test_add_vectors_with_large_numbers():
    a = [1e10, 2e10, 3e10]
    b = [4e10, 5e10, 6e10]
    expected_result = [5e10, 7e10, 9e10]
    assert add_vectors(a, b) == expected_result

def test_subtract_vectors():
    a = [3,4,5,6]
    b = [1,2,3,4]
    expected_result = [2,2,2,2]
    assert subtract_vectors(a, b) == expected_result

def test_subtract_vectors_different_lengths():
    a = [1, 2, 3]
    b = [4, 5]
    try:
        subtract_vectors(a, b)
    except ValueError as e:
        assert str(e) == "Vectors must be of the same length."
    else:
        assert False, "Expected ValueError for vectors of different lengths"

def test_subtract_vectors_empty():
    a = []
    b = []
    expected_result = []
    assert subtract_vectors(a, b) == expected_result

def test_subtract_vectors_negative_numbers():
    a = [-1, -2, -3]
    b = [-4, -5, -6]
    expected_result = [3, 3, 3]
    assert subtract_vectors(a, b) == expected_result  

def test_subtract_vectors_with_floats():
    a = [1.5, 2.5, 3.5]
    b = [4.5, 5.5, 6.5]
    expected_result = [-3.0, -3.0, -3.0]
    assert subtract_vectors(a, b) == expected_result

def test_subtract_vectors_with_mixed_types():
    a = [1, 2.5, 3.55555555]
    b = [4.5, 5, 0]
    expected_result = [-3.5, -2.5, 3.55555555]
    assert subtract_vectors(a, b) == expected_result

def test_subtract_vectors_with_large_numbers():
    a = [1e10, 2e10, 3e10]
    b = [4e10, 5e10, 6e10]
    expected_result = [-3e10, -3e10, -3e10]
    assert subtract_vectors(a, b) == expected_result

def test_subtract_vectors_with_zero():
    a = [0, 0, 0]
    b = [1, 2, 3]
    expected_result = [-1, -2, -3]
    assert subtract_vectors(a, b) == expected_result

def test_scalar_multiply_vector():
    scalar = 2
    vector = [1, 2, 3]
    expected_result = [2, 4, 6]
    assert scalar_multiply_vector(scalar, vector) == expected_result

def test_scalar_multiply_vector_with_zero():
    scalar = 0
    vector = [1, 2, 3]
    expected_result = [0, 0, 0]
    assert scalar_multiply_vector(scalar, vector) == expected_result

def test_scalar_multiply_vector_with_negative_scalar():
    scalar = -1
    vector = [1, 2, 3]
    expected_result = [-1, -2, -3]
    assert scalar_multiply_vector(scalar, vector) == expected_result

def test_scalar_multiply_vector_with_floats():
    scalar = 0.867
    vector = [1, 4, 6]
    expected_result = [0.867, 3.468, 5.202]
    assert scalar_multiply_vector(scalar, vector) == expected_result

def test_scalar_multiply_vector_with_large_numbers():
    scalar = 1e10
    vector = [1, 2, 3]
    expected_result = [1e10, 2e10, 3e10]
    assert scalar_multiply_vector(scalar, vector) == expected_result

def test_scalar_multiply_vector_with_empty_vector():
    scalar = 5
    vector = []
    expected_result = []
    assert scalar_multiply_vector(scalar, vector) == expected_result

def test_scalar_multiply_vector_with_negative_numbers():
    scalar = 3
    vector = [-1, -2, -3]
    expected_result = [-3, -6, -9]
    assert scalar_multiply_vector(scalar, vector) == expected_result

def test_scalar_multiply_vector_with_mixed_types():
    scalar = 2.5
    vector = [1, 2.5, 3.55555555]
    expected_result = [2.5, 6.25, 8.888888875]
    assert scalar_multiply_vector(scalar, vector) == expected_result

def test_dot_product_vector():
    vector1 = [1, 2, 3]
    vector2 = [4, 5, 6]
    expected_result = 32
    assert dot_product_vector(vector1, vector2) == expected_result

def test_dot_product_vector_different_lengths():
    vector1 = [1, 2, 3]
    vector2 = [4, 5]
    try:
        dot_product_vector(vector1, vector2)
    except ValueError as e:
        assert str(e) == "Vectors must be of the same length."
    else:
        assert False, "Expected ValueError for vectors of different lengths"

def test_dot_product_vector_empty():
    vector1 = []
    vector2 = []
    expected_result = 0
    assert dot_product_vector(vector1, vector2) == expected_result

def test_dot_product_vector_with_negative_numbers():
    vector1 = [-1, -2, -3]
    vector2 = [-4, -5, -6]
    expected_result = 32
    assert dot_product_vector(vector1, vector2) == expected_result

def test_dot_product_vector_with_floats():
    vector1 = [1.5, 2.5, 3.5]
    vector2 = [4.5, 5.5, 6.5]
    expected_result = 43.25
    assert dot_product_vector(vector1, vector2) == expected_result

def test_dot_product_vector_with_mixed_types():
    vector1 = [1, 2.5, 3.55555555]
    vector2 = [4.5, 5, 0]
    expected_result = 17.000
    assert dot_product_vector(vector1, vector2) == expected_result

def test_dot_product_vector_with_large_numbers():
    vector1 = [1e10, 2e10, 3e10]
    vector2 = [4e10, 5e10, 6e10]
    expected_result = 3.2e21
    assert dot_product_vector(vector1, vector2) == expected_result

def test_magnitude_vector():
    vector = [3, 4]
    expected_result = 5.0
    assert magnitude_vector(vector) == expected_result

def test_magnitude_vector_empty():
    vector = []
    expected_result = 0.0
    assert magnitude_vector(vector) == expected_result

def test_magnitude_vector_with_negative_numbers():
    vector = [-3, -4]
    expected_result = 5.0
    assert magnitude_vector(vector) == expected_result

def test_magnitude_vector_with_floats():
    vector = [1.5, 2.5, 3.5]
    expected_result = (1.5**2 + 2.5**2 + 3.5**2) ** 0.5
    assert magnitude_vector(vector) == expected_result

def test_magnitude_vector_with_large_numbers():
    vector = [1e10, 2e10, 3e10]
    expected_result = (1e10**2 + 2e10**2 + 3e10**2) ** 0.5
    assert magnitude_vector(vector) == expected_result

def test_magnitude_vector_with_mixed_types():
    vector = [1, 2.5, 3.55555555]
    expected_result = (1**2 + 2.5**2 + 3.55555555**2) ** 0.5
    assert magnitude_vector(vector) == expected_result

def test_magnitude_vector_with_zero():
    vector = [0, 0, 0]
    expected_result = 0.0
    assert magnitude_vector(vector) == expected_result

def test_magnitude_vector_with_single_element():
    vector = [5]
    expected_result = 5.0
    assert magnitude_vector(vector) == expected_result

def test_magnitude_vector_with_single_negative_element():
    vector = [-5]
    expected_result = 5.0
    assert magnitude_vector(vector) == expected_result

def test_vector_normalization():
    vector = [3, 4]
    expected_result = [0.6, 0.8]

    assert vector_normalization(vector) == pytest.approx(expected_result)

def test_vector_normalization_zero_vector():
    vector = [0, 0, 0]

    with pytest.raises(ValueError, match="Cannot normalize a zero vector."):
        vector_normalization(vector)

def test_vector_normalization_with_negative_numbers():
    vector = [-3, -4]
    expected_result = [-0.6, -0.8]

    assert vector_normalization(vector) == pytest.approx(expected_result)

def test_vector_normalization_with_floats():
    vector = [1.5, 2.5, 3.5]
    magnitude = sum(x**2 for x in vector) ** 0.5

    expected_result = [x / magnitude for x in vector]

    assert vector_normalization(vector) == pytest.approx(expected_result)

def test_vector_normalization_with_large_numbers():
    vector = [1e10, 2e10, 3e10]
    magnitude = sum(x**2 for x in vector) ** 0.5

    expected_result = [x / magnitude for x in vector]

    assert vector_normalization(vector) == pytest.approx(expected_result)

def test_vector_normalization_with_mixed_types():
    vector = [1, 2.5, 3.55555555]
    magnitude = sum(x**2 for x in vector) ** 0.5

    expected_result = [x / magnitude for x in vector]

    assert vector_normalization(vector) == pytest.approx(expected_result)

def test_vector_normalization_with_single_element():
    vector = [5]
    expected_result = [1.0]

    assert vector_normalization(vector) == pytest.approx(expected_result)

def test_cross_product():
    assert cross_product_vector([1, 2, 3], [4, 5, 6]) == [-3, 6, -3]

def test_cross_product_with_zero_vector():
    assert cross_product_vector([0, 0, 0], [1, 2, 3]) == [0, 0, 0]

def test_cross_product_parallel_vectors():
    assert cross_product_vector([1, 2, 3], [2, 4, 6]) == [0, 0, 0]

def test_cross_product_perpendicular_unit_vectors():
    assert cross_product_vector([1, 0, 0], [0, 1, 0]) == [0, 0, 1]

def test_cross_product_negative_numbers():
    assert cross_product_vector([-1, 2, 3], [4, -5, 6]) == [27, 18, -3]

def test_cross_product_reversed_order():
    a = [1, 2, 3]
    b = [4, 5, 6]

    assert cross_product_vector(b, a) == [3, -6, 3]

def test_cross_product_invalid_first_dimension():
    with pytest.raises(ValueError):
        cross_product_vector([1, 2], [3, 4, 5])

def test_cross_product_invalid_second_dimension():
    with pytest.raises(ValueError):
        cross_product_vector([1, 2, 3], [4, 5])

def test_vector_division():
    assert vector_division([10, 20, 30], [2, 4, 5]) == [5, 5, 6]

def test_vector_division_with_floats():
    assert vector_division([5, 7, 9], [2, 2, 2]) == [2.5, 3.5, 4.5]

def test_vector_division_with_negative_numbers():
    assert vector_division([-10, 20, -30], [2, -4, 5]) == [-5, -5, -6]

def test_vector_division_by_zero():
    with pytest.raises(ZeroDivisionError, match="Cannot divide by zero."):
        vector_division([10, 20], [2, 0])

def test_vector_division_dimension_mismatch():
    with pytest.raises(ValueError):
        vector_division([10, 20], [2])

def test_vector_division_with_single_element():
    assert vector_division  ([10], [2]) == [5.0]

def test_vector_division_input_unchanged():
    a = [10, 20]
    b = [2, 4]

    vector_division(a, b)

    assert a == [10, 20]
    assert b == [2, 4]

