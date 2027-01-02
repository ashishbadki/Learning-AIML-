# Scientific Computing Lab

A small Python project with educational matrix and vector operations. The
implementation uses only the Python standard library.

## Features

### Matrices

`src/scientific_computing/matrices/operations.py` provides:

- Matrix shape validation and lookup with `get_matrix_shape`
- Element-wise addition and subtraction
- Scalar multiplication and matrix multiplication
- Transposition
- Determinant calculation using Gaussian elimination with partial pivoting
- Matrix inversion using Gauss-Jordan elimination with partial pivoting

Matrices are represented as non-empty lists or tuples of non-empty rows. Rows
must have equal lengths and contain numeric values.

### Vectors

`src/scientific_computing/vectors/operations.py` provides:

- Element-wise addition, subtraction, and division
- Scalar multiplication
- Dot product and magnitude
- Normalization
- 3D cross product

## Usage

Run commands from the `scientific-computing-lab` project directory:

```python
from src.scientific_computing.matrices.operations import add_matrices
from src.scientific_computing.vectors.operations import dot_product_vector

print(add_matrices([[1, 2], [3, 4]], [[5, 6], [7, 8]]))
# [[6, 8], [10, 12]]

print(dot_product_vector([1, 2, 3], [4, 5, 6]))
# 32
```

## Tests

The test suite uses pytest. Install pytest if it is not already available, then
run from the project directory:

```bash
python3 -m pip install pytest
python3 -m pytest tests/test_matrices.py tests/test_vectors.py -q
```

## License

This project is licensed under the Apache License, Version 2.0. See
[LICENSE](LICENSE) for the full text.