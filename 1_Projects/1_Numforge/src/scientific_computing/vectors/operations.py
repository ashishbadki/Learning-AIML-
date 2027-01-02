#Vector scientific computing operations
#input to add vecotors must be integers or floats

def add_vectors(vector1: list, vector2: list) -> list:
    """
    Adds two vectors element-wise.

    Parameters:
    vector1 (list): The first vector.
    vector2 (list): The second vector.

    Returns:
    list: A new vector that is the element-wise sum of vector1 and vector2.
    """
    if len(vector1) != len(vector2):
        raise ValueError("Vectors must be of the same length.")

    resultant_vector = []
    for v1, v2 in zip(vector1, vector2):
        resultant_vector.append(v1 + v2)
    return resultant_vector


def subtract_vectors(vector1: list, vector2: list) -> list:

    """
    Subtracts the second vector from the first vector element-wise.

    Parameters:
    vector1 (list): The first vector.
    vector2 (list): The second vector.

    Returns:
    list: A new vector that is the element-wise difference of vector1 and vector2.
    """
    if len(vector1) != len(vector2):
        raise ValueError("Vectors must be of the same length.")

    resultant_vector = []
    for v1, v2 in zip(vector1, vector2):
        resultant_vector.append(v1 - v2)
    return resultant_vector


def scalar_multiply_vector(scalar: float, vector: list) -> list:
    """
    Multiplies a vector by a scalar.

    Parameters:
    scalar (float): The scalar value to multiply with the vector.
    vector (list): The vector to be multiplied.

    Returns:
    list: A new vector that is the result of multiplying each element of the input vector by the scalar.
    """
    resultant_vector = []
    for v in vector:
        resultant_vector.append(scalar * v)
    return resultant_vector 


def dot_product_vector(vector1: list, vector2: list) -> float:
    """
    Computes the dot product of two vectors.

    Parameters:
    vector1 (list): The first vector.
    vector2 (list): The second vector.

    Returns:
    float: The dot product of vector1 and vector2.
    """
    if len(vector1) != len(vector2):
        raise ValueError("Vectors must be of the same length.")

    dot_product = 0
    for i in range(len(vector1)):
        dot_product += vector1[i] * vector2[i]
    return dot_product


def magnitude_vector(vector:list) -> float:
    """
    Computes the magnitude (length) of a vector.

    Parameters:
    vector (list): The input vector.

    Returns:
    float: The magnitude of the vector.
    """
    squared_value = 0
    for v in vector:
        squared_value += v ** 2
    sqrt_value = squared_value ** 0.5
    return sqrt_value


def vector_normalization(vector: list) -> list:
    """
    Performs normalization of a vector, scaling it to have a magnitude of 1.
    """

    magnitude = magnitude_vector(vector)
    if magnitude == 0:
        raise ValueError("Cannot normalize a zero vector.")
    return scalar_multiply_vector(1 / magnitude, vector)


def cross_product_vector(vector1: list, vector2: list) -> list:
    """
    Computes the cross product of two 3D vectors.

    Parameters:
    vector1 (list): The first vector (must be 3D).
    vector2 (list): The second vector (must be 3D).

    Returns:
    list: A new vector that is the cross product of vector1 and vector2.
    """
    if len(vector1) != 3 or len(vector2) != 3:
        raise ValueError("Both vectors must be 3-dimensional.")

    cross_product = [
        vector1[1] * vector2[2] - vector1[2] * vector2[1],
        vector1[2] * vector2[0] - vector1[0] * vector2[2],
        vector1[0] * vector2[1] - vector1[1] * vector2[0]
    ]
    return cross_product


def vector_division(vector1: list, vector2: list) -> list:
    """
    Divides two vectors element-wise.

    Parameters:
    vector1 (list): The numerator vector.
    vector2 (list): The denominator vector.

    Returns:
    list: A new vector that is the element-wise division of vector1 by vector2.
    """
    if len(vector1) != len(vector2):
        raise ValueError("Vectors must be of the same length.")

    resultant_vector = []
    for v1, v2 in zip(vector1, vector2):
        if v2 == 0:
            raise ZeroDivisionError("Cannot divide by zero.")
        resultant_vector.append(v1 / v2)
    return resultant_vector