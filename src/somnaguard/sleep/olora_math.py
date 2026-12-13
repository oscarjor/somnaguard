"""Exact pure-Python linear algebra for Orthogonal-LoRA (O-LoRA) subspace continual learning.

Implements the orthogonality regularization objective from Wang et al. (EMNLP 2023),
*Orthogonal Subspace Learning for Language Model Continual Learning*:

    L_orth(A_new) = ortho_lambda * sum_i || A_i @ A_new^T ||_F^2

with exact analytical gradients, modified Gram-Schmidt orthogonal projection, and a
normalized subspace overlap metric in [0.0, 1.0]. Zero third-party dependencies so core
SomnaGuard and CPU CI stay lightweight and deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Vector = list[float]
Matrix = list[list[float]]


def zeros(rows: int, cols: int) -> Matrix:
    """Create a ``rows x cols`` zero matrix."""
    if rows < 0 or cols < 0:
        raise ValueError(f"Matrix dimensions must be non-negative, got ({rows}, {cols}).")
    return [[0.0] * cols for _ in range(rows)]


def matrix_shape(mat: Sequence[Sequence[float]]) -> tuple[int, int]:
    """Validate and return ``(rows, cols)`` of a dense 2D matrix."""
    rows = len(mat)
    if rows == 0:
        return (0, 0)
    cols = len(mat[0])
    for idx, row in enumerate(mat):
        if len(row) != cols:
            raise ValueError(f"Ragged matrix: row {idx} has length {len(row)}, expected {cols}.")
    return (rows, cols)


def copy_matrix(mat: Sequence[Sequence[float]]) -> Matrix:
    """Return a deep copy of a 2D float matrix."""
    return [[float(val) for val in row] for row in mat]


def transpose(mat: Sequence[Sequence[float]]) -> Matrix:
    """Return the transpose ``mat^T``."""
    rows, cols = matrix_shape(mat)
    if rows == 0 or cols == 0:
        return []
    return [[float(mat[r][c]) for r in range(rows)] for c in range(cols)]


def dot(u: Sequence[float], v: Sequence[float]) -> float:
    """Compute the Euclidean inner product of two equal-length vectors."""
    if len(u) != len(v):
        raise ValueError(f"Vector length mismatch: {len(u)} vs {len(v)}.")
    return math.fsum(float(a) * float(b) for a, b in zip(u, v, strict=True))


def vec_norm(u: Sequence[float]) -> float:
    """Compute the L2 norm of a vector."""
    return math.sqrt(max(0.0, dot(u, u)))


def normalize_vec(u: Sequence[float], eps: float = 1e-12) -> Vector:
    """Return a unit-norm copy of ``u`` (or zeros if its norm is <= ``eps``)."""
    norm = vec_norm(u)
    if norm <= eps:
        return [0.0] * len(u)
    inv = 1.0 / norm
    return [float(val) * inv for val in u]


def matvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> Vector:
    """Compute matrix-vector product ``mat @ vec``."""
    rows, cols = matrix_shape(mat)
    if cols != len(vec):
        raise ValueError(f"Incompatible shapes for matvec: ({rows}, {cols}) @ ({len(vec)},).")
    return [dot(row, vec) for row in mat]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """Compute dense matrix product ``a @ b``."""
    a_rows, a_cols = matrix_shape(a)
    b_rows, b_cols = matrix_shape(b)
    if a_cols != b_rows:
        raise ValueError(
            f"Incompatible shapes for matmul: ({a_rows}, {a_cols}) @ ({b_rows}, {b_cols})."
        )
    if a_rows == 0 or b_cols == 0:
        return zeros(a_rows, b_cols)
    b_t = transpose(b)
    return [[dot(a_row, b_col) for b_col in b_t] for a_row in a]


def add_matrices(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """Elementwise matrix addition ``a + b``."""
    a_shape = matrix_shape(a)
    b_shape = matrix_shape(b)
    if a_shape != b_shape:
        raise ValueError(f"Incompatible shapes for add_matrices: {a_shape} vs {b_shape}.")
    return [
        [float(x) + float(y) for x, y in zip(ra, rb, strict=True)]
        for ra, rb in zip(a, b, strict=True)
    ]


def sub_matrices(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """Elementwise matrix subtraction ``a - b``."""
    a_shape = matrix_shape(a)
    b_shape = matrix_shape(b)
    if a_shape != b_shape:
        raise ValueError(f"Incompatible shapes for sub_matrices: {a_shape} vs {b_shape}.")
    return [
        [float(x) - float(y) for x, y in zip(ra, rb, strict=True)]
        for ra, rb in zip(a, b, strict=True)
    ]


def scale_matrix(mat: Sequence[Sequence[float]], scalar: float) -> Matrix:
    """Multiply every entry in ``mat`` by ``scalar``."""
    factor = float(scalar)
    return [[float(val) * factor for val in row] for row in mat]


def frobenius_norm_sq(mat: Sequence[Sequence[float]]) -> float:
    """Compute squared Frobenius norm ``||mat||_F^2``."""
    return math.fsum(float(val) * float(val) for row in mat for val in row)


def frobenius_norm(mat: Sequence[Sequence[float]]) -> float:
    """Compute Frobenius norm ``||mat||_F``."""
    return math.sqrt(max(0.0, frobenius_norm_sq(mat)))


def orthogonality_loss(
    a_new: Sequence[Sequence[float]],
    prior_bases: Sequence[Sequence[Sequence[float]]],
    ortho_lambda: float = 0.5,
) -> float:
    """Compute the exact O-LoRA orthogonality penalty.

    .. math::
        \\mathcal{L}_{\\text{orth}}(A_{\\text{new}})
            = \\lambda_{\\text{orth}} \\sum_{i=1}^{t-1} \\| A_i A_{\\text{new}}^\\top \\|_F^2
    """
    if ortho_lambda < 0.0:
        raise ValueError(f"ortho_lambda must be >= 0.0, got {ortho_lambda}.")
    rows_new, dim_new = matrix_shape(a_new)
    if rows_new == 0 or dim_new == 0 or not prior_bases or ortho_lambda == 0.0:
        return 0.0

    a_new_t = transpose(a_new)
    total = 0.0
    for idx, basis in enumerate(prior_bases):
        b_rows, b_dim = matrix_shape(basis)
        if b_rows == 0:
            continue
        if b_dim != dim_new:
            raise ValueError(
                f"Prior basis {idx} has feature dim {b_dim}, expected {dim_new} to match a_new."
            )
        overlap = matmul(basis, a_new_t)
        total += frobenius_norm_sq(overlap)
    return float(ortho_lambda) * total


def orthogonality_grad(
    a_new: Sequence[Sequence[float]],
    prior_bases: Sequence[Sequence[Sequence[float]]],
    ortho_lambda: float = 0.5,
) -> Matrix:
    """Compute the exact analytical gradient of ``orthogonality_loss`` w.r.t. ``a_new``.

    .. math::
        \\nabla_{A_{\\text{new}}} \\mathcal{L}_{\\text{orth}}
            = 2 \\lambda_{\\text{orth}} \\sum_{i=1}^{t-1} (A_i A_{\\text{new}}^\\top)^\\top A_i
    """
    if ortho_lambda < 0.0:
        raise ValueError(f"ortho_lambda must be >= 0.0, got {ortho_lambda}.")
    rows_new, dim_new = matrix_shape(a_new)
    grad = zeros(rows_new, dim_new)
    if rows_new == 0 or dim_new == 0 or not prior_bases or ortho_lambda == 0.0:
        return grad

    a_new_t = transpose(a_new)
    coeff = 2.0 * float(ortho_lambda)
    for idx, basis in enumerate(prior_bases):
        b_rows, b_dim = matrix_shape(basis)
        if b_rows == 0:
            continue
        if b_dim != dim_new:
            raise ValueError(
                f"Prior basis {idx} has feature dim {b_dim}, expected {dim_new} to match a_new."
            )
        # M_i = A_i @ A_new^T has shape (r_i, r_new)
        m_i = matmul(basis, a_new_t)
        # term = M_i^T @ A_i has shape (r_new, d)
        term = matmul(transpose(m_i), basis)
        for r in range(rows_new):
            grad_row = grad[r]
            term_row = term[r]
            for c in range(dim_new):
                grad_row[c] += coeff * term_row[c]
    return grad


def orthonormalize_rows(
    rows: Sequence[Sequence[float]],
    *,
    eps: float = 1e-10,
) -> Matrix:
    """Build an orthonormal row basis via two-pass modified Gram-Schmidt."""
    basis: Matrix = []
    for raw in rows:
        vec = [float(v) for v in raw]
        # Two-pass modified Gram-Schmidt improves numerical stability.
        for _ in range(2):
            for q in basis:
                proj = dot(vec, q)
                if proj != 0.0:
                    vec = [v - proj * q_val for v, q_val in zip(vec, q, strict=True)]
        norm = vec_norm(vec)
        if norm > eps:
            inv = 1.0 / norm
            basis.append([v * inv for v in vec])
    return basis


def project_orthogonal(
    a_new: Sequence[Sequence[float]],
    prior_bases: Sequence[Sequence[Sequence[float]]],
    *,
    eps: float = 1e-10,
) -> Matrix:
    """Project each row of ``a_new`` onto the orthogonal complement of ``prior_bases``.

    Returns a matrix with the same shape as ``a_new`` satisfying
    ``|| A_i @ A_proj^T ||_F ~= 0`` for every prior basis ``A_i``.
    """
    rows_new, dim_new = matrix_shape(a_new)
    if rows_new == 0 or dim_new == 0:
        return copy_matrix(a_new)
    if not prior_bases:
        return copy_matrix(a_new)

    stacked_rows: list[Sequence[float]] = []
    for idx, basis in enumerate(prior_bases):
        b_rows, b_dim = matrix_shape(basis)
        if b_rows == 0:
            continue
        if b_dim != dim_new:
            raise ValueError(
                f"Prior basis {idx} has feature dim {b_dim}, expected {dim_new} to match a_new."
            )
        stacked_rows.extend(basis)

    if not stacked_rows:
        return copy_matrix(a_new)

    q_basis = orthonormalize_rows(stacked_rows, eps=eps)
    projected: Matrix = []
    for row in a_new:
        vec = [float(v) for v in row]
        # Two-pass projection removes residual floating-point drift.
        for _ in range(2):
            for q in q_basis:
                coeff = dot(vec, q)
                if coeff != 0.0:
                    vec = [v - coeff * q_val for v, q_val in zip(vec, q, strict=True)]
        projected.append(vec)
    return projected


def subspace_overlap_score(
    a_new: Sequence[Sequence[float]],
    prior_bases: Sequence[Sequence[Sequence[float]]],
    *,
    eps: float = 1e-12,
) -> float:
    """Compute normalized subspace overlap in ``[0.0, 1.0]`` between ``a_new`` and ``prior_bases``.

    Measures the root fraction of ``||A_new||_F^2`` energy lying inside the union span of
    all prior frozen task bases ``Q = orth(union_i rows(A_i))``:

        overlap = || Q @ A_new^T ||_F / || A_new ||_F

    Returns ``0.0`` when strictly orthogonal (or when ``prior_bases`` is empty) and ``1.0``
    when every row of ``a_new`` lies completely inside the prior task span.
    """
    rows_new, dim_new = matrix_shape(a_new)
    if rows_new == 0 or dim_new == 0 or not prior_bases:
        return 0.0

    energy = frobenius_norm_sq(a_new)
    if energy <= eps:
        return 0.0

    stacked_rows: list[Sequence[float]] = []
    for idx, basis in enumerate(prior_bases):
        b_rows, b_dim = matrix_shape(basis)
        if b_rows == 0:
            continue
        if b_dim != dim_new:
            raise ValueError(
                f"Prior basis {idx} has feature dim {b_dim}, expected {dim_new} to match a_new."
            )
        stacked_rows.extend(basis)

    if not stacked_rows:
        return 0.0

    q_basis = orthonormalize_rows(stacked_rows, eps=1e-10)
    if not q_basis:
        return 0.0

    proj_coeffs = matmul(q_basis, transpose(a_new))
    proj_energy = frobenius_norm_sq(proj_coeffs)
    ratio = math.sqrt(max(0.0, proj_energy) / energy)
    return max(0.0, min(1.0, ratio))
