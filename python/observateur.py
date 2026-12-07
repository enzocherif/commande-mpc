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


# ---------------------------------------------------------------- the same tool on the leader of the project
#
# Each coordinate of the leader (x, y, heading) is modelled as moving at constant speed between two samples:
#     s[k+1] = A s[k],  A = [[1, dt], [0, 1]],  s = (position, speed),  only the position is measured: C = [1, 0].
# The observer works as a filter: predict s- = A s, then correct with the new measurement,
#     s = s- + L (y - C s-),
# so the estimation error follows e[k+1] = (A - L C A) e[k]. Its poles are placed with the same acker() as
# poly_car.m, on the pair (A, C A). The Kalman filter has the same form; its gain comes from the noise levels.

def modele_vitesse(dt):
    return np.array([[1.0, dt], [0.0, 1.0]]), np.array([[1.0, 0.0]])


def gain_place(dt, poles):
    """Gain L (2x1) such that the poles of A - L C A are `poles` (two of them)."""
    A, Cm = modele_vitesse(dt)
    return observateur(A, Cm @ A, poles)


def gain_kalman(dt, sigma_acc, sigma_mes, iterations=2000):
    """Steady-state Kalman gain: the speed changes by white accelerations of std sigma_acc, the position is
    measured with a white noise of std sigma_mes."""
    A, Cm = modele_vitesse(dt)
    G = np.array([[dt * dt / 2], [dt]])
    Q = sigma_acc ** 2 * (G @ G.T)
    R = max(sigma_mes, 1e-6) ** 2
    P = np.eye(2)
    for _ in range(iterations):
        Pm = A @ P @ A.T + Q
        L = Pm @ Cm.T / (Cm @ Pm @ Cm.T + R)
        P = (np.eye(2) - L @ Cm) @ Pm
    return L


def poles_du_gain(L, dt):
    """Poles of A - L C A, to compare a Kalman gain with a placed one."""
    A, Cm = modele_vitesse(dt)
    return np.linalg.eigvals(A - L @ Cm @ A)


def _angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class EstimateurLeader:
    """Leader's speed (v, omega) from its measured poses, one observer per coordinate.

    methode: "place" (poles placed, both at `pole`) or "kalman" (gain from sigma_acc and sigma_mes, each given
    as (x and y, heading)). The heading innovation is wrapped, so a heading that crosses 180 deg is harmless.
    """

    def __init__(self, methode="place", pole=0.6, sigma_acc=(0.5, 1.5), sigma_mes=(0.02, 0.02)):
        self.methode, self.pole = methode, pole
        self.sigma_acc, self.sigma_mes = sigma_acc, sigma_mes
        self._gains = {}
        self.reinitialiser()

    def reinitialiser(self):
        self.s = None                  # 3 x 2: (position, speed) of x, y and heading
        self.t = None

    def gains(self, dt):
        cle = round(dt, 6)
        if cle not in self._gains:
            if self.methode == "kalman":
                g = [gain_kalman(dt, self.sigma_acc[i], self.sigma_mes[i]) for i in (0, 0, 1)]
            else:
                g = [gain_place(dt, (self.pole, self.pole))] * 3
            self._gains[cle] = np.hstack(g).T          # 3 x 2
        return self._gains[cle]

    def mettre_a_jour(self, t, pose):
        """New measured pose (x, y, theta) at time t; returns the estimated (v, omega)."""
        y = np.asarray(pose, float)
        if self.s is None:
            self.s = np.column_stack([y, np.zeros(3)])
            self.t = t
            return np.zeros(2)
        dt = t - self.t
        if dt <= 0:
            return self.vitesse()
        self.t = t
        L = self.gains(dt)
        pred = self.s[:, 0] + dt * self.s[:, 1]
        innov = y - pred
        innov[2] = _angle(innov[2])
        self.s = np.column_stack([pred + L[:, 0] * innov, self.s[:, 1] + L[:, 1] * innov])
        return self.vitesse()

    def vitesse(self):
        if self.s is None:
            return np.zeros(2)
        th = self.s[2, 0]
        return np.array([self.s[0, 1] * np.cos(th) + self.s[1, 1] * np.sin(th), self.s[2, 1]])


if __name__ == "__main__":
    K = observateur()
    print("characteristic polynomial of Ad:", np.round(np.poly(AD), 4))
    print("eigenvalues of Ad:", np.round(np.linalg.eigvals(AD), 4))
    print("rank of the observability matrix:", np.linalg.matrix_rank(observabilite()))
    print("K =", np.round(K.ravel(), 4))
    print("characteristic polynomial of Ad - K C:", np.round(np.poly(AD - K @ C), 6))
