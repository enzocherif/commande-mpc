"""Leader-follower tracking of two TurtleBots joined by a 1.5 m cable: P, PI and MPC followers.

Python version of the SYSMER 3A project (ROS 1, Qualisys, `mpc_control_law.py` in the report's appendix A.1).
A leader is driven by a scripted joystick; a follower must keep its distance between 0.5 m and 1.5 m.

Both robots are unicycles: x' = v cos(theta), y' = v sin(theta), theta' = omega, with the Kobuki limits
(0.7 m/s, 180 deg/s). The controllers run at 10 Hz, as in the lab, and see the poses the motion capture gives
(yaw wrapped to [-pi, pi)).

    res = simuler(CorrecteurPI())
    res = simuler(CorrecteurMPC(MPC_TP))          # the lab's MPC
    res = simuler(CorrecteurMPC(MPC_CORRIGE))     # the same with its problems fixed
    print(bilan(res))
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from observateur import EstimateurLeader

DT = 0.1                      # control period of the lab: rospy.Rate(10)
PAS = 0.01                    # integration step of the simulated robots
V_MAX, W_MAX = 0.7, math.pi   # Kobuki base: 0.7 m/s, 180 deg/s
D_MIN, D_MAX = 0.5, 1.5       # cable: collision below 0.5 m, too much tension above 1.5 m
D_SECU = 1.4                  # extra limit of the lab's MPC
ARRET, REPRISE = 1.4, 1.1     # leader stops above 1.4 m and drives again below 1.1 m (joy_controller_mpc2)
JOY_V, JOY_W = 0.5, 0.5 * math.pi   # leader full stick: 0.5 m/s and 90 deg/s
ACCEL_LISSEUR = (0.3, 0.9)    # acceleration limits (m/s^2, rad/s^2) of a cautious velocity smoother (not measured)
BRUIT_LIDAR = (0.02, 0.02)    # measurement noise (m, rad), standard deviation: lidar or odometry, not motion capture

# Scripted joystick of the leader: (duration s, v m/s, omega rad/s). One run of 50 s with the situations
# the report describes: straight lines at full speed, curves, stops, a half-turn on the spot that brings the leader
# back towards the follower, and a heading that crosses +-180 deg.
SCENARIO = (
    (2.0, 0.0, 0.0),        # waits
    (6.0, 0.5, 0.0),        # full speed
    (4.0, 0.4, 0.5),        # left curve (115 deg)
    (3.0, 0.5, 0.0),
    (3.0, 0.0, 0.0),        # stops
    (2.0, 0.0, JOY_W),      # half-turn on the spot: the heading crosses 180 deg
    (5.0, 0.5, 0.0),        # drives back past the follower
    (2.0, 0.45, 0.8),       # slalom
    (2.0, 0.45, -0.8),
    (2.0, 0.45, 0.8),
    (2.0, 0.45, -0.8),
    (3.0, 0.5, 0.0),
    (4.0, 0.3, -1.0),       # tight right turn
    (4.0, 0.5, 0.0),
    (6.0, 0.0, 0.0),        # stops: the follower should settle at its distance
)
SCENARIOS = {"lab": SCENARIO}


def angle(a):
    """Wrap an angle (or an array of angles) to [-pi, pi)."""
    return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi


def avancer(etat, v, w, dt):
    """Exact motion of a unicycle at constant (v, omega) for dt (arc of circle)."""
    x, y, th = etat
    if abs(w) < 1e-9:
        return np.array([x + v * dt * math.cos(th), y + v * dt * math.sin(th), th])
    return np.array([x + v / w * (math.sin(th + w * dt) - math.sin(th)),
                     y - v / w * (math.cos(th + w * dt) - math.cos(th)), th + w * dt])


def mesure(etat, bruit=(0.0, 0.0), rng=None):
    """What the sensor gives: the pose with the yaw wrapped to [-pi, pi), plus white noise of standard deviation
    bruit = (position m, yaw rad). The lab's motion capture is close to bruit = (0, 0)."""
    x, y, th = etat
    if rng is not None and (bruit[0] or bruit[1]):
        x, y = x + bruit[0] * rng.standard_normal(), y + bruit[0] * rng.standard_normal()
        th = th + bruit[1] * rng.standard_normal()
    return np.array([x, y, float(angle(th))])


def rampe(vit, cible, accel, dt):
    """Velocity (v, omega) moving towards the command at no more than accel = (m/s^2, rad/s^2); None: at once."""
    if accel is None:
        return np.asarray(cible, float)
    return vit + np.clip(np.asarray(cible) - vit, -np.asarray(accel) * dt, np.asarray(accel) * dt)


def rampe_douce(vit, cible, accel, dt):
    """rampe() with a tanh instead of the clip, for the MPC's model: a clip is flat beyond the reachable velocity,
    so the solver sees no gradient there and stops; tanh keeps a slope and differs from the clip by little."""
    m = np.asarray(accel) * dt
    return vit + m * np.tanh((np.asarray(cible) - vit) / m)


def joystick(t, scenario=SCENARIO):
    """Leader command at time t; (0, 0) after the end of the scenario."""
    for duree, v, w in scenario:
        if t < duree:
            return v, w
        t -= duree
    return 0.0, 0.0


def duree_scenario(scenario=SCENARIO):
    return sum(s[0] for s in scenario)


# ---------------------------------------------------------------- P and PI (proportional_control.py, pi_control.py)

@dataclass
class CorrecteurP:
    """proportional_control.py: v = Kp_d (d - d_opt), omega = Kp_a (bearing to the leader - yaw)."""
    kp_d: float = 10.0
    kp_a: float = 10.0
    v_sat: float = 10.0          # V_sat of the code; the Kobuki itself stops at 0.7 m/s
    d_opt: float = 1.0           # 0.5 (d_min + d_max)
    nom: str = "P"

    def reinitialiser(self):
        self.info = {}

    def commande(self, leader, suiveur, t=0.0):
        dx, dy = leader[0] - suiveur[0], leader[1] - suiveur[1]
        e = math.hypot(dx, dy) - self.d_opt
        v = max(min(self.kp_d * e, self.v_sat), -self.v_sat)
        w = self.kp_a * float(angle(math.atan2(dy, dx) - suiveur[2]))
        return v, w


@dataclass
class CorrecteurPI:
    """pi_control.py: PI on the distance and on the bearing, integrals clamped to +-1, |v| <= 1, |omega| <= 2."""
    kp_d: float = 4.0
    ki_d: float = 1.0
    kp_a: float = 4.0
    ki_a: float = 1.0
    i_max: float = 1.0
    v_sat: float = 1.0
    w_sat: float = 2.0
    d_opt: float = 1.0
    dt: float = DT
    nom: str = "PI"

    def reinitialiser(self):
        self.i_d = self.i_a = 0.0
        self.info = {}

    def commande(self, leader, suiveur, t=0.0):
        dx, dy = leader[0] - suiveur[0], leader[1] - suiveur[1]
        e = math.hypot(dx, dy) - self.d_opt
        ea = float(angle(math.atan2(dy, dx) - suiveur[2]))
        self.i_d = max(min(self.i_d + e * self.dt, self.i_max), -self.i_max)
        self.i_a = max(min(self.i_a + ea * self.dt, self.i_max), -self.i_max)
        v = max(min(self.kp_d * e + self.ki_d * self.i_d, self.v_sat), -self.v_sat)
        w = max(min(self.kp_a * ea + self.ki_a * self.i_a, self.w_sat), -self.w_sat)
        return v, w


# ---------------------------------------------------------------- MPC (mpc_control_law.py)

@dataclass(frozen=True)
class ReglagesMPC:
    """Settings of the MPC. The defaults are those of mpc_control_law.py (MPC_TP)."""
    horizon: int = 20                    # N steps of DT: 2 s
    blocs: int = 1                       # commands over the horizon; lab: one, held 20 steps
    d_opt: float = 0.8                   # target point d_opt behind the leader
    q: tuple = (50.0, 50.0, 10.0)        # weights on x, y, theta
    r: float = 5e-6                      # weight on the command
    poids_final: float = 10.0            # last step weighted 10 times
    bornes_v: tuple = (-1.0, 1.0)        # Bounds(lb=[-1, -2], ub=[1, 1]) in the code
    bornes_w: tuple = (-2.0, 1.0)
    filtre: float = 0.5                  # low-pass on the published command (filter_alpha)
    seuil_init: float = 0.6              # constraints switched off below 0.6 m
    # fixes, all off in the lab's version
    angle_continu: bool = False          # heading error wrapped to [-pi, pi)
    predire_leader: bool = False         # leader moved forward at its current speed over the horizon
    contrainte_horizon: bool = False     # distance limits on every predicted step (else the first step only)
    poids_distance: float = 0.0          # weight on (d - d_opt)^2 at every step
    r_delta: float = 0.0                 # weight on the command changes
    marge: float = 0.0                   # safety margin inside [d_min, 1.4]
    poids_contrainte: float = 1e4        # penalty that stands for the hard constraints
    # realism (section 11 of the README)
    accel: tuple | None = None           # acceleration limits known to the model; None: velocities change at once
    fenetre_vitesse: int = 2             # leader poses used to estimate its speed (2: finite difference)
    estimateur: str = "poses"            # leader's speed: "poses" (fit of the last poses), "place", "kalman"
    pole_observateur: float = 0.6        # "place": both poles of each coordinate's observer
    nom: str = "MPC (lab)"


MPC_TP = ReglagesMPC()
MPC_CORRIGE = ReglagesMPC(
    blocs=4, bornes_v=(-V_MAX, V_MAX), bornes_w=(-W_MAX, W_MAX), filtre=1.0, seuil_init=0.0,
    angle_continu=True, predire_leader=True, contrainte_horizon=True, poids_distance=50.0, r_delta=2.0,
    q=(0.3, 0.3, 0.3), r=1.0, marge=0.1, d_opt=1.0, nom="MPC (fixed)")
# the fixed MPC that knows the acceleration limits and estimates the leader's speed over 0.3 s of noisy poses
MPC_REALISTE = replace(MPC_CORRIGE, accel=ACCEL_LISSEUR, fenetre_vitesse=4, nom="MPC (realistic)")


class CorrecteurMPC:
    """Nonlinear MPC on the unicycle model, solved by grid search then Levenberg-Marquardt (NumPy only).

    The lab solved the same problem with scipy.optimize (bounds and inequality constraints). Here the constraints
    become a heavy quadratic penalty, so a step where no command meets them still returns the least bad command
    (a solver also returns its last iterate when it fails); such steps are counted in info["echec"].
    """

    def __init__(self, reglages: ReglagesMPC = MPC_TP):
        self.reglages = reglages
        self.nom = reglages.nom
        self.reinitialiser()

    # -- state of the controller
    def reinitialiser(self):
        g = self.reglages
        self.u_prec = np.zeros(2)                 # last published command (filter, command changes)
        self.U = np.zeros((g.blocs, 2))           # last solution, warm start
        self.t_prec = None
        self.twist_leader = np.zeros(2)
        self.estimateur = estimateur_leader(g)    # leader's speed, used when the leader is predicted
        self.vit = np.zeros(2)                    # follower's velocity as the model believes it (accel limits)
        self.n_echecs = 0                         # steps where no command meets the distance limits
        self.info = {}
        n_v, n_w = 15, 17
        vs = np.linspace(*g.bornes_v, n_v)
        ws = np.linspace(*g.bornes_w, n_w)
        self.grille = np.stack(np.meshgrid(vs, ws, indexing="ij"), -1).reshape(-1, 1, 2)
        self.lo = np.array([g.bornes_v[0], g.bornes_w[0]])
        self.hi = np.array([g.bornes_v[1], g.bornes_w[1]])

    # -- model
    def _derouler(self, x0, U):
        """Euler roll-out of the follower (the model of pympc's Turtlebot), U: (B, blocs, 2) -> (B, N, 3)."""
        g = self.reglages
        B = U.shape[0]
        idx = np.minimum(np.arange(g.horizon) * g.blocs // g.horizon, g.blocs - 1)
        u = U[:, idx, :]
        x = np.empty((B, g.horizon, 3))
        px, py, th = np.full(B, x0[0]), np.full(B, x0[1]), np.full(B, x0[2])
        vit = np.tile(self.vit, (B, 1))
        for k in range(g.horizon):
            if g.accel is None:
                v, w = u[:, k, 0], u[:, k, 1]
            else:
                vit = rampe_douce(vit, u[:, k, :], g.accel, DT)
                v, w = vit[:, 0], vit[:, 1]
            px = px + v * np.cos(th) * DT
            py = py + v * np.sin(th) * DT
            th = th + w * DT
            x[:, k, 0], x[:, k, 1], x[:, k, 2] = px, py, th
        return x

    def _leader_futur(self, leader):
        """Leader over the horizon: its current pose repeated (lab), or moved forward at its estimated speed."""
        g = self.reglages
        L = np.tile(leader, (g.horizon, 1)).astype(float)
        if g.predire_leader:
            v, w = self.twist_leader
            th = leader[2] + w * DT * np.arange(1, g.horizon + 1)
            th_milieu = th - w * DT / 2
            L[:, 0] = leader[0] + np.cumsum(v * DT * np.cos(th_milieu))
            L[:, 1] = leader[1] + np.cumsum(v * DT * np.sin(th_milieu))
            L[:, 2] = th
        return L

    def _residus(self, U, x0, L, cible, contraintes):
        """Residuals whose sum of squares is the cost, for a batch of command sequences U: (B, blocs, 2)."""
        g = self.reglages
        X = self._derouler(x0, U)
        poids = np.ones(g.horizon)
        poids[-1] = g.poids_final
        sp = np.sqrt(poids)[None, :]
        e = X - cible[None]
        if g.angle_continu:
            e[..., 2] = angle(e[..., 2])
        r = [np.sqrt(g.q[i]) * e[..., i] * sp for i in range(3)]
        pas = g.horizon / g.blocs
        r.append(np.sqrt(g.r * pas) * U.reshape(len(U), -1))
        if g.r_delta:
            du = np.diff(np.concatenate([np.broadcast_to(self.u_prec, (len(U), 1, 2)), U], 1), axis=1)
            r.append(np.sqrt(g.r_delta) * (du / np.array([V_MAX, W_MAX])).reshape(len(U), -1))
        d = np.hypot(X[..., 0] - L[None, :, 0], X[..., 1] - L[None, :, 1])
        if g.poids_distance:
            r.append(np.sqrt(g.poids_distance) * (d - g.d_opt) * sp)
        if contraintes:
            dc = d if g.contrainte_horizon else d[:, :1]
            w = math.sqrt(g.poids_contrainte)
            r.append(w * np.maximum(0.0, D_MIN + g.marge - dc))
            r.append(w * np.maximum(0.0, dc - (D_SECU - g.marge)))
        return np.concatenate([a.reshape(len(U), -1) for a in r], 1), d

    def _violation(self, U, x0, L, contraintes):
        if not contraintes:
            return 0.0
        g = self.reglages
        _, d = self._residus(U[None], x0, L, L, True)
        dc = d[0] if g.contrainte_horizon else d[0, :1]
        return float(max(np.max(D_MIN - dc), np.max(dc - D_SECU), 0.0))

    # -- one control step
    def commande(self, leader, suiveur, t=0.0):
        g = self.reglages
        t0 = time.perf_counter()
        leader = np.asarray(leader, float)
        x0 = np.asarray(suiveur, float)
        # the velocity reached since the last command, as the model believes it. With a delayed command this
        # runs ahead of the real one, which is about the velocity the robot will have when the new command lands
        if self.t_prec is not None and g.accel is not None:
            self.vit = rampe(self.vit, self.u_prec, g.accel, max(t - self.t_prec, 0.0))
        self.twist_leader = self.estimateur.mettre_a_jour(t, leader)
        self.t_prec = t

        L = self._leader_futur(leader)
        cible = L.copy()
        cible[:, 0] -= g.d_opt * np.cos(L[:, 2])
        cible[:, 1] -= g.d_opt * np.sin(L[:, 2])
        if not g.predire_leader:                             # compute_objective(): the target never moves
            cible[:, 2] = leader[2]
        d0 = math.hypot(leader[0] - x0[0], leader[1] - x0[1])
        contraintes = d0 >= g.seuil_init
        if not g.contrainte_horizon:                         # constraint on the first step, current leader pose
            L = np.tile(leader, (g.horizon, 1))

        # start: best constant command of a grid, or the last solution shifted by one step
        dep = np.concatenate([np.repeat(self.grille, g.blocs, 1),
                              np.concatenate([self.U[1:], self.U[-1:]])[None], self.U[None]])
        r, _ = self._residus(dep, x0, L, cible, contraintes)
        f = np.einsum("ij,ij->i", r, r)
        U = dep[int(np.argmin(f))].copy()
        U = self._levenberg(U, x0, L, cible, contraintes)

        viol = self._violation(U, x0, L, contraintes)
        self.n_echecs += viol > 1e-3
        self.U = U
        u = g.filtre * U[0] + (1 - g.filtre) * self.u_prec
        self.u_prec = u
        self.info = {"prediction": self._derouler(x0, U[None])[0], "cible": cible, "leader": L,
                     "echec": viol > 1e-3, "temps": time.perf_counter() - t0,
                     "twist_leader": self.twist_leader.copy()}
        return float(u[0]), float(u[1])

    def _levenberg(self, U, x0, L, cible, contraintes, iterations=12):
        n = U.size
        h = 1e-5
        lam = 1e-3
        r0, _ = self._residus(U[None], x0, L, cible, contraintes)
        r0 = r0[0]
        f0 = r0 @ r0
        for _ in range(iterations):
            P = U.ravel()[None] + h * np.eye(n)
            R, _ = self._residus(P.reshape(n, *U.shape), x0, L, cible, contraintes)
            J = (R - r0[None]).T / h
            A = J.T @ J
            gr = J.T @ r0
            ameliore = False
            for _ in range(6):
                pas = np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-9 * np.eye(n)), -gr)
                Un = np.clip(U.ravel() + pas, np.tile(self.lo, U.shape[0]), np.tile(self.hi, U.shape[0]))
                rn, _ = self._residus(Un.reshape(1, *U.shape), x0, L, cible, contraintes)
                fn = rn[0] @ rn[0]
                if fn < f0:
                    ameliore = True
                    lam = max(lam / 3, 1e-7)
                    if f0 - fn < 1e-10 * (1 + f0):
                        return Un.reshape(U.shape)
                    U, r0, f0 = Un.reshape(U.shape), rn[0], fn
                    break
                lam *= 10
            if not ameliore:
                break
        return U


def vitesse_leader(poses):
    """Leader's (v, omega) from its last poses [(t, (x, y, theta)), ...]: least-squares slopes of x, y and the
    unwrapped heading against time. The fitted velocity is the mean one over the window, so it is projected on
    the mean heading (the heading at the middle of the window)."""
    t = np.array([p[0] for p in poses])
    P = np.array([p[1] for p in poses])
    th = np.unwrap(P[:, 2])
    tc = t - t.mean()
    pente = tc @ (np.column_stack([P[:, :2], th]) - [P[:, 0].mean(), P[:, 1].mean(), th.mean()]) / (tc @ tc)
    cap = th.mean()
    return np.array([pente[0] * math.cos(cap) + pente[1] * math.sin(cap), pente[2]])


class EstimateurPoses:
    """Leader's speed fitted on its last n poses (vitesse_leader), then smoothed half and half with the previous
    estimate. n = 2 is the finite difference of the lab's code. Same interface as observateur.EstimateurLeader."""

    def __init__(self, n=2):
        self.n = max(2, n)
        self.reinitialiser()

    def reinitialiser(self):
        self.poses = deque(maxlen=self.n)
        self.twist = np.zeros(2)

    def mettre_a_jour(self, t, pose):
        if self.poses and t <= self.poses[-1][0]:
            return self.twist
        self.poses.append((t, np.array(pose, float)))
        if len(self.poses) >= 2:
            self.twist = 0.5 * self.twist + 0.5 * vitesse_leader(self.poses)
        return self.twist


def estimateur_leader(g):
    """The leader's speed estimator that the MPC settings g ask for."""
    if g.estimateur == "poses":
        return EstimateurPoses(g.fenetre_vitesse)
    return EstimateurLeader(g.estimateur, pole=g.pole_observateur, sigma_mes=BRUIT_LIDAR)


# ---------------------------------------------------------------- simulation

class Simulation:
    """The pair, advanced one integration step (PAS) at a time; simuler() runs it over a whole scenario.

    periode: real period of the follower's loop (0.1 s in theory; longer when the computer cannot keep up).
    retard: time between the pose measurement and the command reaching the follower.
    arret_leader: leader stops above 1.4 m and drives again below 1.1 m, as in joy_controller_mpc2.py.
    clavier: the leader follows self.manette (v, omega) instead of the scenario.
    accel: acceleration limits of both robots (m/s^2, rad/s^2), e.g. ACCEL_LISSEUR; None: velocities change at once.
    bruit: standard deviation of the noise on the measured poses (m, rad), e.g. BRUIT_LIDAR; graine: its seed.
    """

    def __init__(self, correcteur, scenario=SCENARIO, periode=DT, retard=0.0, arret_leader=False,
                 depart_suiveur=(-1.0, 0.0, 0.0), clavier=False, accel=None, bruit=(0.0, 0.0), graine=0):
        self.correcteur = correcteur
        self.scenario, self.periode, self.retard = scenario, periode, retard
        self.accel, self.bruit = accel, tuple(bruit)
        self.rng = np.random.default_rng(graine)
        self.arret_leader, self.clavier = arret_leader, clavier
        self.manette = (0.0, 0.0)
        correcteur.reinitialiser()
        self.k_ctrl = max(1, int(round(periode / PAS)))
        self.k_joy = int(round(DT / PAS))
        self.k_ret = int(round(retard / PAS))
        self.i = 0
        self.L = np.zeros(3)
        self.F = np.array(depart_suiveur, float)
        self.uL = np.zeros(2)
        self.uF = np.zeros(2)
        self.vL = np.zeros(2)                        # velocities the robots really have (accel limits)
        self.vF = np.zeros(2)
        self.file = deque()                          # (step at which it applies, command)
        self.stop = False
        self.h = {k: [] for k in ("leader", "suiveur", "cmd_leader", "cmd_suiveur", "vit_suiveur", "arret_leader")}
        self.temps, self.echecs, self.predictions = [], [], {}
        self.info = {}

    @property
    def t(self):
        return self.i * PAS

    def remplacer(self, correcteur):
        """New follower controller, the robots stay where they are (keyboard mode)."""
        correcteur.reinitialiser()
        if hasattr(correcteur, "vit"):                       # the robot is already moving
            correcteur.vit = self.vF.copy()
        self.correcteur = correcteur
        self.file.clear()

    def pas(self, integrer=True):
        i = self.i
        L, F = self.L, self.F
        d = math.hypot(L[0] - F[0], L[1] - F[1])
        if i % self.k_joy == 0:
            v, w = self.manette if self.clavier else joystick(i * PAS, self.scenario)
            if self.arret_leader:
                if d > ARRET:
                    self.stop = True
                elif d < REPRISE:
                    self.stop = False
            self.uL = np.array([0.0, 0.0] if self.stop else [v, w])
        if i % self.k_ctrl == 0:
            u = self.correcteur.commande(mesure(L, self.bruit, self.rng), mesure(F, self.bruit, self.rng), i * PAS)
            info = getattr(self.correcteur, "info", {})
            self.info = info
            if "temps" in info:
                self.temps.append(info["temps"])
                self.echecs.append(info["echec"])
                if i % (5 * self.k_ctrl) == 0:
                    self.predictions[i] = (info["prediction"], info["cible"])
            self.file.append((i + self.k_ret, np.array(u, float)))
        while self.file and self.file[0][0] <= i:
            self.uF = self.file.popleft()[1]
        uF = np.array([np.clip(self.uF[0], -V_MAX, V_MAX), np.clip(self.uF[1], -W_MAX, W_MAX)])
        uL = np.array([np.clip(self.uL[0], -V_MAX, V_MAX), np.clip(self.uL[1], -W_MAX, W_MAX)])
        for k, val in (("leader", L), ("suiveur", F), ("cmd_leader", uL), ("cmd_suiveur", uF),
                       ("vit_suiveur", self.vF), ("arret_leader", self.stop)):
            self.h[k].append(val)
        if integrer:
            self.vL = rampe(self.vL, uL, self.accel, PAS)
            self.vF = rampe(self.vF, uF, self.accel, PAS)
            self.L = avancer(L, *self.vL, PAS)
            self.F = avancer(F, *self.vF, PAS)
            self.i += 1

    def resultat(self):
        h = {k: np.array(v) for k, v in self.h.items()}
        n = len(h["leader"])
        L, F = h["leader"], h["suiveur"]
        c = self.correcteur
        return {"t": np.arange(n) * PAS, "leader": L, "suiveur": F,
                "d": np.hypot(L[:, 0] - F[:, 0], L[:, 1] - F[:, 1]), "cmd_leader": h["cmd_leader"],
                "cmd_suiveur": h["cmd_suiveur"], "vit_suiveur": h["vit_suiveur"], "arret_leader": h["arret_leader"].astype(bool),
                "periode": self.periode, "retard": self.retard, "nom": c.nom,
                "d_opt": getattr(c, "d_opt", None) or c.reglages.d_opt,
                "temps_calcul": np.array(self.temps), "echecs": np.array(self.echecs, bool),
                "predictions": self.predictions}


def simuler(correcteur, scenario=SCENARIO, periode=DT, retard=0.0, arret_leader=False, duree=None,
            depart_suiveur=(-1.0, 0.0, 0.0), accel=None, bruit=(0.0, 0.0), graine=0):
    """Simulate the pair over the scenario (see Simulation for the arguments)."""
    duree = duree_scenario(scenario) if duree is None else duree
    sim = Simulation(correcteur, scenario, periode, retard, arret_leader, depart_suiveur,
                     accel=accel, bruit=bruit, graine=graine)
    n = int(round(duree / PAS))
    for _ in range(n):
        sim.pas()
    sim.pas(integrer=False)
    return sim.resultat()


def agitation(res):
    """Roughness of the speed command: standard deviation of its change from one control step to the next,
    divided by the loop period (m/s^2)."""
    k = max(1, int(round(res["periode"] / PAS)))
    return float(np.std(np.diff(res["cmd_suiveur"][::k, 0]))) / (k * PAS)


def bilan(res, debut=2.0):
    """Statistics of the distance, as in Table 7 and 8 of the report, plus the time outside the cable limits."""
    m = res["t"] >= debut
    d = res["d"][m]
    dt = PAS
    ech = res["d"][::int(round(DT / PAS))]
    b = {"moyenne": float(d.mean()), "min": float(d.min()), "max": float(d.max()), "ecart_type": float(d.std()),
         "rms": float(np.sqrt(np.mean((d - res["d_opt"]) ** 2))),
         "t_trop_pres": float((d < D_MIN).sum() * dt), "t_trop_loin": float((d > D_MAX).sum() * dt),
         "saut_max": float(np.max(np.abs(np.diff(ech)))),
         "agitation_v": agitation(res),
         "distance_suiveur": float(np.sum(np.hypot(*np.diff(res["suiveur"][:, :2], axis=0).T)))}
    if len(res["temps_calcul"]):
        b["calcul_moyen_ms"] = 1e3 * float(res["temps_calcul"].mean())
        b["calcul_max_ms"] = 1e3 * float(res["temps_calcul"].max())
        b["echecs"] = int(res["echecs"].sum())
    return b


# Values measured in the lab (report, Table 7 and text of section 6; Table 8 swaps the P and PI rows)
RAPPORT = {"P": {"moyenne": 1.065, "min": 0.922, "max": 1.122, "ecart_type": 0.0519},
           "PI": {"moyenne": 1.067, "min": 0.921, "max": 1.123, "ecart_type": 0.0525},
           "MPC (lab)": {"moyenne": 1.089, "min": 0.184, "max": 1.530, "ecart_type": 0.2804}}


def correcteurs():
    """The four followers compared in the README."""
    return [CorrecteurP(), CorrecteurPI(), CorrecteurMPC(MPC_TP), CorrecteurMPC(MPC_CORRIGE)]


def saut_possible(periode, v_leader=JOY_V, v_suiveur=V_MAX):
    """Largest change of distance between two samples: both robots moving apart at full speed."""
    return (v_leader + v_suiveur) * periode


__all__ = [n for n in dir() if not n.startswith("_")] + ["replace"]
