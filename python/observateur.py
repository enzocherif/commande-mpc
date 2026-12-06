"""Observer of poly_car.m: discrete model (Ad, Bd, C), gain placed with Ackermann's formula.

    K = observateur()            # gain such that the poles of Ad - K C are 0.1, 0.1, 0.1
"""
from __future__ import annotations

import numpy as np

AD = np.array([[0.5, 1.0, 0.0],
               [-1.0, 0.0, 1.0],
               [0.25, 0.0, 0.0]])
BD = np.array([[0.58], [-1.06], [0.45]])
C = np.array([[1.0, 0.0, 0.0]])
POLES = (0.1, 0.1, 0.1)


def observabilite(A=AD, C=C):
    """Observability matrix [C; CA; CA^2; ...]."""
    n = A.shape[0]
    return np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(n)])


def commandabilite(A=AD, B=BD):
    n = A.shape[0]
    return np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(n)])


def acker(A, B, poles):
    """MATLAB's acker: state feedback K (single input) such that eig(A - B K) = poles.

    K = [0 ... 0 1] Ctrb^-1 phi(A), with phi the desired characteristic polynomial.
    """
    n = A.shape[0]
    coef = np.poly(poles)                         # s^n + a1 s^(n-1) + ... + an
    phi = sum(c * np.linalg.matrix_power(A, n - i) for i, c in enumerate(coef))
    e = np.zeros((1, n))
    e[0, -1] = 1.0
    return e @ np.linalg.solve(commandabilite(A, B), phi)


def observateur(A=AD, C=C, poles=POLES):
    """Observer gain K (column), by duality: acker(A', C', poles)'."""
    return acker(A.T, C.T, poles).T


def erreur_estimation(K, e0=(1.0, -1.0, 0.5), n=8, A=AD, C=C):
    """Estimation error e[k+1] = (A - K C) e[k], from e0."""
    At = A - K @ C
    e = [np.array(e0, float)]
    for _ in range(n):
        e.append(At @ e[-1])
    return np.array(e)


if __name__ == "__main__":
    K = observateur()
    print("characteristic polynomial of Ad:", np.round(np.poly(AD), 4))
    print("eigenvalues of Ad:", np.round(np.linalg.eigvals(AD), 4))
    print("rank of the observability matrix:", np.linalg.matrix_rank(observabilite()))
    print("K =", np.round(K.ravel(), 4))
    print("characteristic polynomial of Ad - K C:", np.round(np.poly(AD - K @ C), 6))
