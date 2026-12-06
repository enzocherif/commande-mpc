"""Checks of the simulation, the lab's controllers and the observer.

    python test_suivi.py        (or: pytest test_suivi.py)
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

import observateur as O
import suivi as S


def test_unicycle_exact():
    """The arc-of-circle step matches a fine Euler integration."""
    x = np.array([0.3, -0.2, 2.9])
    v, w, T = 0.5, 1.3, 1.0
    e = x.copy()
    for _ in range(100000):
        e = e + T / 100000 * np.array([v * math.cos(e[2]), v * math.sin(e[2]), w])
    assert np.allclose(S.avancer(x, v, w, T), e, atol=1e-5)
    assert np.allclose(S.avancer(x, v, 0.0, T), x + [v * math.cos(2.9), v * math.sin(2.9), 0])


def test_angle():
    assert np.isclose(S.angle(3 * math.pi / 2), -math.pi / 2)
    assert np.isclose(S.angle(-3 * math.pi / 2), math.pi / 2)
    assert np.allclose(S.mesure([1, 2, 7.0]), [1, 2, 7.0 - 2 * math.pi])


def test_p_comme_le_code():
    """proportional_control.py: v = 10 (d - 1), omega = 10 * bearing error, wrapped."""
    c = S.CorrecteurP()
    c.reinitialiser()
    v, w = c.commande([1.2, 0.0, 0.0], [0.0, 0.0, 0.3])
    assert np.isclose(v, 10 * 0.2) and np.isclose(w, -3.0)
    v, w = c.commande([-1.0, 0.0, 0.0], [0.0, 0.0, 3.0])       # leader behind: bearing pi, error wrapped
    assert np.isclose(w, 10 * float(S.angle(math.pi - 3.0)))
    assert c.commande([3.0, 0, 0], [0, 0, 0])[0] == 10.0        # V_sat of the code


def test_pi_comme_le_code():
    """pi_control.py: integrals clamped to +-1, |v| <= 1, |omega| <= 2."""
    c = S.CorrecteurPI()
    c.reinitialiser()
    v, w = c.commande([1.1, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert np.isclose(v, 4 * 0.1 + 1 * 0.1 * 0.1) and w == 0
    for _ in range(200):
        c.commande([3.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert c.i_d == 1.0
    assert c.commande([3.0, 3.0, 0.0], [0.0, 0.0, 0.0]) == (1.0, 2.0)


def test_gain_equivalent_du_mpc_du_tp():
    """One command held over the horizon towards a fixed point: v = 0.603 (error), so it trails 1.63 m."""
    w = np.ones(20)
    w[-1] = 10
    t = 0.1 * np.arange(1, 21)
    k = (w * t).sum() / (w * t * t).sum()
    assert abs(k - 0.6028) < 1e-4
    c = S.CorrecteurMPC(replace(S.MPC_TP, seuil_init=99.0, filtre=1.0))
    c.reinitialiser()
    v, _ = c.commande([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert abs(v - k * 0.2) < 2e-3                             # 0.2 m from the target 0.8 m behind
    r = S.simuler(S.CorrecteurMPC(replace(S.MPC_TP, seuil_init=99.0)), scenario=((30.0, 0.5, 0.0),))
    assert abs(r["d"][-1] - (0.8 + 0.5 / k)) < 2e-3


def test_bornes_du_tp():
    """Bounds(lb=[-1, -2], ub=[1, 1]): the lab's MPC cannot turn left faster than 1 rad/s."""
    c = S.CorrecteurMPC(S.MPC_TP)
    c.reinitialiser()
    _, w = c.commande([0.0, 1.5, math.pi / 2], [0.0, 0.0, -math.pi / 2])
    assert w <= 1.0 * 0.5 + 1e-9                                # filtered: half of at most 1 rad/s
    c = S.CorrecteurMPC(replace(S.MPC_TP, filtre=1.0))
    c.reinitialiser()
    _, w = c.commande([0.0, 1.5, math.pi / 2], [0.0, 0.0, -math.pi / 2])
    assert np.isclose(w, 1.0)


def test_mpc_du_tp_reproduit_le_rapport():
    """With the leader's stop, as in the lab: the report measured mean 1.089, min 0.184, max 1.530, std 0.280."""
    b = S.bilan(S.simuler(S.CorrecteurMPC(S.MPC_TP), arret_leader=True))
    assert 1.0 < b["moyenne"] < 1.2 and b["min"] < S.D_MIN and 1.3 < b["max"] < 1.6
    assert 0.2 < b["ecart_type"] < 0.35


def test_suiveurs_p_pi_et_mpc_corrige_dans_les_limites():
    for c in (S.CorrecteurP(), S.CorrecteurPI(), S.CorrecteurMPC(S.MPC_CORRIGE)):
        b = S.bilan(S.simuler(c))
        assert b["t_trop_pres"] == 0 and b["t_trop_loin"] == 0, c.nom
        assert abs(b["moyenne"] - 1.0) < 0.05 and b["ecart_type"] < 0.07, c.nom
    b = S.bilan(S.simuler(S.CorrecteurMPC(S.MPC_CORRIGE), retard=0.4))
    assert b["t_trop_pres"] == 0 and b["t_trop_loin"] == 0


def test_mpc_du_tp_sort_des_limites():
    b = S.bilan(S.simuler(S.CorrecteurMPC(S.MPC_TP)))
    assert b["t_trop_loin"] > 3 and b["t_trop_pres"] > 0.5 and b["echecs"] > 50


def test_arret_du_leader():
    """joy_controller_mpc2.py: stop above 1.4 m, drive again below 1.1 m."""
    r = S.simuler(S.CorrecteurMPC(S.MPC_TP), arret_leader=True)
    a, d = r["arret_leader"], r["d"]
    debuts = np.flatnonzero(a[1:] & ~a[:-1]) + 1
    fins = np.flatnonzero(~a[1:] & a[:-1]) + 1
    assert len(debuts) >= 1
    assert np.all(d[debuts - 1] > S.ARRET - 0.02) and np.all(d[fins - 1] < S.REPRISE + 0.02)
    assert np.all(r["cmd_leader"][a] == 0)


def test_saut_de_distance():
    """1.34 m -> 1.54 m in one sample needs at least 0.17 s between two samples (both robots at full speed)."""
    assert S.saut_possible(0.1) < 0.2
    assert S.saut_possible(0.2 / 1.2) >= 0.2 - 1e-12
    for c in S.correcteurs():
        assert S.bilan(S.simuler(c))["saut_max"] <= S.saut_possible(S.DT) + 1e-9


def test_mpc_assez_rapide():
    """One step of the fixed MPC fits in the 100 ms of the loop."""
    r = S.simuler(S.CorrecteurMPC(S.MPC_CORRIGE), duree=10.0)
    assert r["temps_calcul"].mean() < 0.05


def test_observateur_poly_car():
    """poly_car.m: acker places the three poles of Ad - K C at 0.1."""
    K = O.observateur()
    assert np.allclose(K.ravel(), [0.2, -0.97, 0.249], atol=1e-12)
    assert np.allclose(np.poly(O.AD - K @ O.C), np.poly([0.1, 0.1, 0.1]), atol=1e-12)
    assert np.linalg.matrix_rank(O.observabilite()) == 3
    e = O.erreur_estimation(K, n=12)
    assert np.abs(e[-1]).max() < 1e-6


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for n, f in tests:
        t = time.time()
        f()
        print(f"ok      {n}  ({time.time() - t:.1f} s)")
