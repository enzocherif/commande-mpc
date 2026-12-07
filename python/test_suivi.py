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


def test_rampe_d_acceleration():
    """The velocity moves towards the command at no more than the limit; without a limit it jumps there."""
    v = np.zeros(2)
    for _ in range(50):                                 # 0.5 s at 0.3 m/s^2 and 0.9 rad/s^2
        v = S.rampe(v, [0.7, -3.0], S.ACCEL_LISSEUR, S.PAS)
    assert np.allclose(v, [0.15, -0.45])
    assert np.allclose(S.rampe(v, [0.7, -3.0], None, S.PAS), [0.7, -3.0])
    r = S.simuler(S.CorrecteurP(), accel=S.ACCEL_LISSEUR, duree=10.0)
    dv = np.abs(np.diff(r["vit_suiveur"], axis=0)) / S.PAS
    assert (dv <= np.array(S.ACCEL_LISSEUR) + 1e-9).all()
    # the MPC's smooth ramp stays close to the clip
    vs = np.linspace(-1, 1, 41)
    assert np.abs(S.rampe_douce(0.0, vs, 0.3, S.DT) - S.rampe(0.0, vs, 0.3, S.DT)).max() < 0.008


def test_observateur_du_leader_poles():
    """The leader's observer: placed poles are where asked; the Kalman gain is stable, and slower (poles nearer
    to 1) when the measurement is noisier."""
    for dt in (0.1, 0.3):
        for p in (0.2, 0.6):
            L = O.gain_place(dt, (p, p))
            assert np.allclose(O.poles_du_gain(L, dt), [p, p], atol=1e-6)
    lent = np.abs(O.poles_du_gain(O.gain_kalman(S.DT, 0.5, 0.05), S.DT)).max()
    vif = np.abs(O.poles_du_gain(O.gain_kalman(S.DT, 0.5, 0.005), S.DT)).max()
    assert vif < lent < 1


def test_observateur_du_leader_exact():
    """Without noise the observers converge to the true speed: straight line (heading near 180 deg) and
    rotation on the spot through 180 deg."""
    for v, w, th0 in ((0.4, 0.0, 3.1), (0.0, 1.0, 2.0)):
        for est in (O.EstimateurLeader("place", pole=0.6), O.EstimateurLeader("kalman"), S.EstimateurPoses(4)):
            e = np.array([0.5, -0.3, th0])
            for k in range(60):
                twist = est.mettre_a_jour(k * S.DT, S.mesure(e))
                e = S.avancer(e, v, w, S.DT)
            assert np.allclose(twist, [v, w], atol=1e-6), (type(est).__name__, twist)


def test_kalman_dans_le_mpc():
    """With 2 cm of noise, the fixed MPC with the Kalman estimate is as precise as with the finite difference
    and its speed command is much smoother (README section 12)."""
    r2 = S.bilan(S.simuler(S.CorrecteurMPC(S.MPC_CORRIGE), bruit=S.BRUIT_LIDAR, graine=0))
    rk = S.bilan(S.simuler(S.CorrecteurMPC(replace(S.MPC_CORRIGE, estimateur="kalman")), bruit=S.BRUIT_LIDAR,
                           graine=0))
    assert rk["ecart_type"] < r2["ecart_type"] + 0.003
    assert rk["agitation_v"] < 0.7 * r2["agitation_v"]


def test_situations_aleatoires():
    """Robustness draws: 30 s of joystick within the stick's limits, the drawn values in their ranges, and the
    same seed gives the same situation."""
    import robustesse as R
    for g in range(30):
        t = R.tirage(g)
        sc = np.array(t["scenario"])
        assert np.isclose(sc[:, 0].sum(), R.DUREE) and (sc[:, 0] > 0).all()
        assert (np.abs(sc[:, 1]) <= S.JOY_V + 1e-12).all() and (np.abs(sc[:, 2]) <= S.JOY_W + 1e-12).all()
        assert R.ACCEL[0] <= t["accel"][0] <= R.ACCEL[1] and np.isclose(t["accel"][1], 3 * t["accel"][0])
        assert R.BRUIT[0] <= t["bruit"][0] <= R.BRUIT[1] and R.RETARD[0] <= t["retard"] <= R.RETARD[1] + 1e-9
    assert R.tirage(7) == R.tirage(7) and R.tirage(7) != R.tirage(8)


def test_taux_de_reussite():
    """Success rate and its 95 % Wilson interval (known values: 8 out of 10 gives 0.490 to 0.943)."""
    import robustesse as R
    d = {"suiveur": np.array([n for n in R.SUIVEURS for _ in range(10)]),
         "reussi": np.array([1.0] * 8 + [0.0] * 2 + [1.0] * 40)}
    for c in ("min", "max", "ecart_type", "hors", "calcul_ms"):
        d[c] = np.zeros(50)
    r = R.resume(d)
    assert np.isclose(r["P"]["reussite"], 0.8)
    assert np.allclose(r["P"]["ic"], (0.490, 0.943), atol=1e-3)
    assert r["PI"]["reussite"] == 1.0 and r["PI"]["ic"][1] <= 1.0 + 1e-12


def test_changement_de_suiveur():
    """Keyboard mode: a new MPC starts from the speed the follower already has, not from rest."""
    sim = S.Simulation(S.CorrecteurP(), clavier=True, accel=S.ACCEL_LISSEUR)
    sim.manette = (S.JOY_V, 0.0)
    for _ in range(300):
        sim.pas()
    assert sim.vF[0] > 0.3
    sim.remplacer(S.CorrecteurMPC(S.MPC_REALISTE))
    assert np.allclose(sim.correcteur.vit, sim.vF)


def test_agitation_selon_la_periode():
    """The roughness is measured per control step, whatever the loop period."""
    for periode in (0.1, 0.3):
        r = S.simuler(S.CorrecteurP(), periode=periode, duree=10.0)
        k = int(round(periode / S.PAS))
        attendu = np.std(np.diff(r["cmd_suiveur"][::k, 0])) / periode
        assert np.isclose(S.agitation(r), attendu) and S.agitation(r) > 0


def test_vitesse_du_leader():
    """Least-squares speed: close to exact on a circle, and a finite difference with two poses."""
    poses, e = [], np.array([0.0, 0.0, 3.0])
    for k in range(6):                                  # 0.4 m/s, 0.8 rad/s; the heading crosses 180 deg
        poses.append((k * S.DT, S.mesure(e)))
        e = S.avancer(e, 0.4, 0.8, S.DT)
    v, w = S.vitesse_leader(poses)
    assert abs(w - 0.8) < 1e-9 and abs(v - 0.4) < 0.005    # a line fitted on an arc is a little shorter
    (t0, p0), (t1, p1) = poses[-2:]
    cap = p0[2] + S.angle(p1[2] - p0[2]) / 2
    fd = ((p1[0] - p0[0]) * math.cos(cap) + (p1[1] - p0[1]) * math.sin(cap)) / S.DT
    assert np.isclose(S.vitesse_leader(poses[-2:])[0], fd)


def test_bruit_reproductible():
    """The noise has the asked standard deviation and the same seed gives the same run."""
    rng = np.random.default_rng(1)
    m = np.array([S.mesure([1.0, 2.0, 0.5], S.BRUIT_LIDAR, rng) for _ in range(4000)])
    assert np.allclose(m.std(0), [0.02, 0.02, 0.02], rtol=0.06)
    r1 = S.simuler(S.CorrecteurP(), bruit=S.BRUIT_LIDAR, graine=3, duree=5.0)
    r2 = S.simuler(S.CorrecteurP(), bruit=S.BRUIT_LIDAR, graine=3, duree=5.0)
    assert np.array_equal(r1["d"], r2["d"])


def test_realisme():
    """Acceleration limited to 0.3 m/s^2 and noise of 2 cm: P and the fixed MPC leave the limits, the MPC that
    knows the acceleration limit and estimates the leader's speed over 4 poses does not (README section 11)."""
    kw = dict(accel=S.ACCEL_LISSEUR, bruit=S.BRUIT_LIDAR, graine=0)
    hors = lambda b: b["t_trop_pres"] + b["t_trop_loin"]
    assert hors(S.bilan(S.simuler(S.CorrecteurP(), **kw))) > 5.0
    assert hors(S.bilan(S.simuler(S.CorrecteurMPC(S.MPC_CORRIGE), **kw))) > 1.0
    b = S.bilan(S.simuler(S.CorrecteurMPC(S.MPC_REALISTE), **kw))
    assert hors(b) == 0.0 and b["echecs"] == 0 and b["calcul_moyen_ms"] < 50


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    for n, f in tests:
        t = time.time()
        f()
        print(f"ok      {n}  ({time.time() - t:.1f} s)")
