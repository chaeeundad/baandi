#!/usr/bin/env python3
"""Cancellation-free shell-operator residual ||P P^H - Q Q^H||_F via thin QR.

Avoids binary64 catastrophic cancellation in Tr((P^H P)^2) + Tr((Q^H Q)^2) - 2||P^H Q||_F^2,
which falsely evaluates to 0.0 for P = [[1.0]], Q = [[1.0 + 1e-10]] even though the true
operator residual is 2.00000016548e-10 > 1e-10.

Method: form an orthonormal basis U of span([P, Q]) by modified Gram-Schmidt (reorthogonalized)
so P = U R_P and Q = U R_Q with small (k x m) factors (k <= 2m). Then
    P P^H - Q Q^H = U (R_P R_P^H - R_Q R_Q^H) U^H
and using D = R_P - R_Q:
    R_P R_P^H - R_Q R_Q^H = D R_P^H + R_Q D^H   (or 0.5*(D*(R_P+R_Q)^H + (R_P+R_Q)*D^H))
which has exact Frobenius norm ||P P^H - Q Q^H||_F without subtracting large equal norms.
"""
from __future__ import annotations

import math
from typing import Sequence

Matrix = list[list[complex]]


def _as_complex_matrix(mat: Sequence[Sequence[complex | float]]) -> Matrix:
    rows = [[complex(v) for v in row] for row in mat]
    if not rows or not rows[0]:
        raise ValueError("matrix must be non-empty")
    ncols = len(rows[0])
    if any(len(r) != ncols for r in rows):
        raise ValueError("ragged matrix")
    return rows


def _col_dot(a: Sequence[complex], b: Sequence[complex]) -> complex:
    return sum(x.conjugate() * y for x, y in zip(a, b))


def _col_norm(a: Sequence[complex]) -> float:
    return math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in a))


def thin_qr_basis(cols: list[list[complex]], tol: float = 1e-15) -> list[list[complex]]:
    """Twice-orthogonalized modified Gram-Schmidt orthonormal basis for column vectors."""
    basis: list[list[complex]] = []
    for raw in cols:
        v = list(raw)
        n0 = _col_norm(v)
        if n0 == 0.0:
            continue
        for _ in range(2):
            for u in basis:
                proj = _col_dot(u, v)
                v = [vi - proj * ui for vi, ui in zip(v, u)]
        n = _col_norm(v)
        if n > tol * max(1.0, n0):
            basis.append([vi / n for vi in v])
    return basis


def _project(basis: list[list[complex]], mat: Matrix) -> Matrix:
    nrows = len(mat)
    ncols = len(mat[0])
    k = len(basis)
    cols = [[mat[r][c] for r in range(nrows)] for c in range(ncols)]
    return [[_col_dot(basis[i], cols[c]) for c in range(ncols)] for i in range(k)]


def shell_operator_residual(
    p_mat: Sequence[Sequence[complex | float]],
    q_mat: Sequence[Sequence[complex | float]],
) -> tuple[float, float]:
    """Return (abs_frobenius, rel_frobenius) of ||P P^H - Q Q^H||_F without cancellation."""
    p = _as_complex_matrix(p_mat)
    q = _as_complex_matrix(q_mat)
    if len(p) != len(q) or len(p[0]) != len(q[0]):
        raise ValueError("P and Q must have identical shape (N_pw x m)")
    nrows = len(p)
    ncols = len(p[0])
    p_cols = [[p[r][c] for r in range(nrows)] for c in range(ncols)]
    q_cols = [[q[r][c] for r in range(nrows)] for c in range(ncols)]
    # Seed thin QR with P columns plus (Q - P) difference columns so small perturbations stay resolved.
    diff_cols = [[qc - pc for pc, qc in zip(p_cols[c], q_cols[c])] for c in range(ncols)]
    basis = thin_qr_basis(p_cols + diff_cols)
    if not basis:
        return 0.0, 0.0
    rp = _project(basis, p)
    rq = _project(basis, q)
    k = len(basis)
    # Signed factor difference M = 0.5 * ((R_P - R_Q)(R_P + R_Q)^H + (R_P + R_Q)(R_P - R_Q)^H)
    diff = [[rp[i][c] - rq[i][c] for c in range(ncols)] for i in range(k)]
    summ = [[rp[i][c] + rq[i][c] for c in range(ncols)] for i in range(k)]
    err_sq = 0.0
    ref_sq = 0.0
    for i in range(k):
        for j in range(k):
            t1 = sum(diff[i][c] * summ[j][c].conjugate() for c in range(ncols))
            t2 = sum(summ[i][c] * diff[j][c].conjugate() for c in range(ncols))
            m_ij = 0.5 * (t1 + t2)
            err_sq += m_ij.real * m_ij.real + m_ij.imag * m_ij.imag
            p_ij = sum(rp[i][c] * rp[j][c].conjugate() for c in range(ncols))
            ref_sq += p_ij.real * p_ij.real + p_ij.imag * p_ij.imag
    abs_err = math.sqrt(err_sq)
    ref_norm = math.sqrt(ref_sq)
    rel_err = abs_err / ref_norm if ref_norm > 0.0 else abs_err
    return abs_err, rel_err


def verify_same_shell_operator(
    p_mat: Sequence[Sequence[complex | float]],
    q_mat: Sequence[Sequence[complex | float]],
    rel_tol: float = 1e-10,
) -> dict[str, float | bool]:
    abs_err, rel_err = shell_operator_residual(p_mat, q_mat)
    return {
        "abs_frobenius": abs_err,
        "rel_frobenius": rel_err,
        "threshold": rel_tol,
        "passed": rel_err <= rel_tol,
    }
