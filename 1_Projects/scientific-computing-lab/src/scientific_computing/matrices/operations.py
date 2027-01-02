
# ==========================================
# MATRIX VALIDATION
# ==========================================

def _validate_matrix(matrix):
    """
    Validate matrix structure and numerical elements.
    """

    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise ValueError("Matrix cannot be empty.")

    if not all(isinstance(row, (list, tuple)) for row in matrix):
        raise ValueError("Matrix must contain rows.")

    if not matrix[0]:
        raise ValueError("Matrix rows cannot be empty.")

    columns = len(matrix[0])

    for row in matrix:
        if len(row) != columns:
            raise ValueError("All rows must have equal length.")

        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Matrix elements must be numeric.")

    return len(matrix), columns


def get_matrix_shape(matrix):
    """
    Return the dimensions of a matrix.
    """

    rows, columns = _validate_matrix(matrix)
    return rows, columns


# ==========================================
# 1. MATRIX ADDITION
# ==========================================

def add_matrices(matrix_a, matrix_b):
    """
    Add two matrices element-wise.
    """

    rows_a, columns_a = _validate_matrix(matrix_a)
    rows_b, columns_b = _validate_matrix(matrix_b)

    if (rows_a, columns_a) != (rows_b, columns_b):
        raise ValueError("Matrices must have the same dimensions.")

    result = []

    for i in range(rows_a):
        row = []

        for j in range(columns_a):
            row.append(matrix_a[i][j] + matrix_b[i][j])

        result.append(row)

    return result


# ==========================================
# 2. MATRIX SUBTRACTION
# ==========================================

def subtract_matrices(matrix_a, matrix_b):
    """
    Subtract two matrices element-wise.
    """

    rows_a, columns_a = _validate_matrix(matrix_a)
    rows_b, columns_b = _validate_matrix(matrix_b)

    if (rows_a, columns_a) != (rows_b, columns_b):
        raise ValueError("Matrices must have the same dimensions.")

    result = []

    for i in range(rows_a):
        row = []

        for j in range(columns_a):
            row.append(matrix_a[i][j] - matrix_b[i][j])

        result.append(row)

    return result


# ==========================================
# 3. SCALAR MULTIPLICATION
# ==========================================

def scalar_multiply_matrix(matrix, scalar):
    """
    Multiply every matrix element by a scalar.
    """

    rows, columns = _validate_matrix(matrix)

    if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
        raise ValueError("Scalar must be numeric.")

    result = []

    for i in range(rows):
        row = []

        for j in range(columns):
            row.append(matrix[i][j] * scalar)

        result.append(row)

    return result


# ==========================================
# 4. MATRIX MULTIPLICATION
# ==========================================

def multiply_matrices(matrix_a, matrix_b):
    """
    Perform matrix multiplication.
    """

    rows_a, columns_a = _validate_matrix(matrix_a)
    rows_b, columns_b = _validate_matrix(matrix_b)

    if columns_a != rows_b:
        raise ValueError(
            "Number of columns in first matrix must equal "
            "number of rows in second matrix."
        )

    result = []

    for i in range(rows_a):
        row = []

        for j in range(columns_b):
            total = 0

            for k in range(columns_a):
                total += matrix_a[i][k] * matrix_b[k][j]

            row.append(total)

        result.append(row)

    return result


# ==========================================
# 5. MATRIX TRANSPOSE
# ==========================================

def transpose_matrix(matrix):
    """
    Convert matrix rows into columns.
    """

    rows, columns = _validate_matrix(matrix)

    result = []

    for j in range(columns):
        row = []

        for i in range(rows):
            row.append(matrix[i][j])

        result.append(row)

    return result


# ==========================================
# 6. MATRIX DETERMINANT
# ==========================================

def matrix_determinant(matrix):
    """
    Calculate determinant using Gaussian elimination
    with partial pivoting.
    """

    rows, columns = _validate_matrix(matrix)

    if rows != columns:
        raise ValueError("Determinant requires a square matrix.")

    if rows == 1:
        return matrix[0][0]

    work = [list(map(float, row)) for row in matrix]
    determinant = 1.0
    n = rows

    for i in range(n):
        pivot_row = max(
            range(i, n),
            key=lambda r: abs(work[r][i])
        )

        pivot = work[pivot_row][i]

        if pivot == 0:
            return 0.0

        if pivot_row != i:
            work[i], work[pivot_row] = work[pivot_row], work[i]
            determinant *= -1

        pivot = work[i][i]
        determinant *= pivot

        for j in range(i + 1, n):
            factor = work[j][i] / pivot

            for k in range(i + 1, n):
                work[j][k] -= factor * work[i][k]

    return determinant


# ==========================================
# 7. MATRIX INVERSE
# ==========================================

def inverse_matrix(matrix):
    """
    Calculate matrix inverse using Gauss-Jordan elimination
    with partial pivoting.
    """

    rows, columns = _validate_matrix(matrix)

    if rows != columns:
        raise ValueError("Inverse requires a square matrix.")

    n = rows

    work = [
        [float(value) for value in row]
        for row in matrix
    ]

    identity = [
        [float(i == j) for j in range(n)]
        for i in range(n)
    ]

    for i in range(n):

        pivot_row = max(
            range(i, n),
            key=lambda r: abs(work[r][i])
        )

        pivot = work[pivot_row][i]

        if abs(pivot) < 1e-12:
            raise ValueError("Matrix is singular and has no inverse.")

        if pivot_row != i:
            work[i], work[pivot_row] = work[pivot_row], work[i]
            identity[i], identity[pivot_row] = (
                identity[pivot_row],
                identity[i]
            )

        pivot = work[i][i]

        for j in range(n):
            work[i][j] /= pivot
            identity[i][j] /= pivot

        for k in range(n):

            if k == i:
                continue

            factor = work[k][i]

            for j in range(n):
                work[k][j] -= factor * work[i][j]
                identity[k][j] -= factor * identity[i][j]

    return identity
