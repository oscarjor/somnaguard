"""Unit tests for exact O-LoRA linear algebra, analytical gradients, and Gram-Schmidt projection."""

from __future__ import annotations

import random

import pytest

from somnaguard.sleep.olora_math import (
    copy_matrix,
    matmul,
    orthogonality_grad,
    orthogonality_loss,
    orthonormalize_rows,
    project_orthogonal,
    subspace_overlap_score,
    transpose,
)


def _rand_matrix(rows: int, cols: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def test_orthogonality_loss_edge_cases_and_exact_value() -> None:
    a_new = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    prior_orth = [[0.0, 0.0, 1.0]]

    assert orthogonality_loss(a_new, [], ortho_lambda=0.5) == 0.0
    assert orthogonality_loss(a_new, [prior_orth], ortho_lambda=0.0) == 0.0
    assert orthogonality_loss(a_new, [prior_orth], ortho_lambda=0.5) == pytest.approx(
        0.0, abs=1e-12
    )

    # Overlap with [[2.0, 0.0, 0.0]] -> A_i @ A_new^T = [[2.0, 0.0]] -> ||.||_F^2 = 4.0 -> 0.5 * 4 = 2.0
    prior_overlap = [[2.0, 0.0, 0.0]]
    assert orthogonality_loss(a_new, [prior_overlap], ortho_lambda=0.5) == pytest.approx(2.0)

    with pytest.raises(ValueError, match="ortho_lambda"):
        orthogonality_loss(a_new, [prior_overlap], ortho_lambda=-0.1)


def test_orthogonality_grad_matches_central_finite_differences() -> None:
    a_new = _rand_matrix(4, 10, seed=11)
    prior_1 = _rand_matrix(3, 10, seed=22)
    prior_2 = _rand_matrix(2, 10, seed=33)
    prior_bases = [prior_1, prior_2]
    ortho_lambda = 0.75

    analytical = orthogonality_grad(a_new, prior_bases, ortho_lambda=ortho_lambda)
    eps = 1e-6

    max_err = 0.0
    for r in range(len(a_new)):
        for c in range(len(a_new[0])):
            a_plus = copy_matrix(a_new)
            a_minus = copy_matrix(a_new)
            a_plus[r][c] += eps
            a_minus[r][c] -= eps
            fd = (
                orthogonality_loss(a_plus, prior_bases, ortho_lambda=ortho_lambda)
                - orthogonality_loss(a_minus, prior_bases, ortho_lambda=ortho_lambda)
            ) / (2.0 * eps)
            max_err = max(max_err, abs(analytical[r][c] - fd))

    assert max_err < 1e-6


def test_project_orthogonal_drives_overlap_and_loss_to_zero() -> None:
    prior_1 = _rand_matrix(3, 16, seed=101)
    prior_2 = _rand_matrix(3, 16, seed=202)
    a_new = _rand_matrix(4, 16, seed=303)

    before_overlap = subspace_overlap_score(a_new, [prior_1, prior_2])
    assert 0.1 < before_overlap <= 1.0

    projected = project_orthogonal(a_new, [prior_1, prior_2])
    after_overlap = subspace_overlap_score(projected, [prior_1, prior_2])
    after_loss = orthogonality_loss(projected, [prior_1, prior_2], ortho_lambda=0.5)

    assert after_overlap < 1e-10
    assert after_loss < 1e-18

    # Direct inner-product check: A_i @ A_proj^T == 0 for every prior basis.
    for basis in (prior_1, prior_2):
        prod = matmul(basis, transpose(projected))
        max_entry = max(abs(val) for row in prod for val in row)
        assert max_entry < 1e-10


def test_subspace_overlap_score_bounds_and_exact_span() -> None:
    basis = _rand_matrix(4, 12, seed=55)
    # Exact copy of basis lies 100% inside span -> overlap == 1.0.
    assert subspace_overlap_score(basis, [basis]) == pytest.approx(1.0, abs=1e-9)
    # Empty prior bases -> 0.0.
    assert subspace_overlap_score(basis, []) == 0.0
    # Orthonormalize produces orthonormal rows (Q @ Q^T == I).
    q = orthonormalize_rows(basis)
    gram = matmul(q, transpose(q))
    for i in range(len(q)):
        for j in range(len(q)):
            expected = 1.0 if i == j else 0.0
            assert gram[i][j] == pytest.approx(expected, abs=1e-10)


def test_dimension_mismatch_raises_value_error() -> None:
    a_new = _rand_matrix(2, 8, seed=1)
    bad_prior = _rand_matrix(2, 6, seed=2)
    with pytest.raises(ValueError, match="feature dim"):
        orthogonality_loss(a_new, [bad_prior])
    with pytest.raises(ValueError, match="feature dim"):
        orthogonality_grad(a_new, [bad_prior])
    with pytest.raises(ValueError, match="feature dim"):
        project_orthogonal(a_new, [bad_prior])
    with pytest.raises(ValueError, match="feature dim"):
        subspace_overlap_score(a_new, [bad_prior])
