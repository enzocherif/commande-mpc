"""Figures of the main README, written to ../docs/figures/.

    python figures_rapport.py                 # all of them (about 10 min)
    python figures_rapport.py comparaison     # only some
    python figures_rapport.py capture_appli   # screenshot of the interface (needs a display)
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import observateur as O
import robustesse as R
import suivi as S

DOSSIER = Path(__file__).resolve().parent.parent / "docs" / "figures"
COUL = {"P": "#2F6DB5", "PI": "#2E9E5B", "MPC (lab)": "#C0392B", "MPC (fixed)": "#8E44AD",
        "MPC (realistic)": "#D68910", "leader": "#333333"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10, "legend.frameon": False})


def _faire(nom):
    return {"P": S.CorrecteurP, "PI": S.CorrecteurPI,
            "MPC (lab)": lambda: S.CorrecteurMPC(S.MPC_TP),
            "MPC (fixed)": lambda: S.CorrecteurMPC(S.MPC_CORRIGE),
            "MPC (realistic)": lambda: S.CorrecteurMPC(S.MPC_REALISTE)}[nom]()


NOMS = ("P", "PI", "MPC (lab)", "MPC (fixed)")


@lru_cache(None)
def _run(nom, periode=S.DT, retard=0.0, arret=False):
    return S.simuler(_faire(nom), periode=periode, retard=retard, arret_leader=arret)


def _bandes(ax):
    ax.axhspan(0, S.D_MIN, color="#C0392B", alpha=0.08, lw=0)
    ax.axhspan(S.D_MAX, 2.0, color="#C0392B", alpha=0.08, lw=0)
    ax.axhline(S.D_MIN, color="#C0392B", lw=0.8, ls="--")
    ax.axhline(S.D_MAX, color="#C0392B", lw=0.8, ls="--")
    ax.text(0.5, S.D_MAX + 0.03, "cable limit 1.5 m", color="#C0392B", fontsize=8)
    ax.text(0.5, S.D_MIN - 0.09, "collision risk 0.5 m", color="#C0392B", fontsize=8)


def _robot(ax, etat, coul, r=0.17):
    x, y, th = etat
    ax.add_patch(plt.Circle((x, y), r, fc="white", ec=coul, lw=1.5, zorder=5))
    ax.plot([x, x + r * math.cos(th)], [y, y + r * math.sin(th)], color=coul, lw=1.5, zorder=6)


def _sauver(fig, nom):
    DOSSIER.mkdir(parents=True, exist_ok=True)
    fig.savefig(DOSSIER / nom, bbox_inches="tight")
    plt.close(fig)
    print("  ", nom)


# ---------------------------------------------------------------- figures

def scenario():
    r = _run("P")
    t, L = r["t"], r["leader"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    a.plot(L[:, 0], L[:, 1], color=COUL["leader"], lw=2)
    debut = 0.0
    for k, (duree, v, w) in enumerate(S.SCENARIO):
        i = int(round((debut + duree / 2) / S.PAS))
        if k in (1, 2, 5, 6, 7, 12, 14):
            a.annotate(str(k + 1), L[i, :2], textcoords="offset points", xytext=(6, 6), fontsize=8, color="#555")
        debut += duree
    _robot(a, L[0], COUL["leader"])
    _robot(a, r["suiveur"][0], COUL["P"])
    a.text(-1.2, -0.8, "start: leader at (0, 0),\nfollower 1 m behind", fontsize=8)
    a.set_aspect("equal")
    a.set_xlabel("x (m)")
    a.set_ylabel("y (m)")
    a.set_title("Leader path (numbers: segments of the script)")
    b.plot(t, r["cmd_leader"][:, 0], color=COUL["leader"], label="v (m/s)")
    b.plot(t, r["cmd_leader"][:, 1], color="#D68910", label="ω (rad/s)")
    b2 = b.twinx()
    b2.plot(t, np.degrees(S.angle(L[:, 2])), color="#999", lw=0.8, ls=":")
    b2.set_ylabel("leader heading as measured (deg)", color="#888")
    b2.set_yticks([-180, -90, 0, 90, 180])
    b2.spines["right"].set_visible(True)
    b2.grid(False)
    b.set_xlabel("time (s)")
    b.set_title("Leader commands (joystick script)")
    b.legend(loc="lower left")
    _sauver(fig, "01_scenario.png")


def retard_mpc():
    """Why the lab's MPC trails: one command held over the horizon and a target that does not move."""
    ligne = ((30.0, 0.5, 0.0),)
    sans = replace(S.MPC_TP, seuil_init=99.0)
    r1 = S.simuler(S.CorrecteurMPC(sans), scenario=ligne)
    r2 = S.simuler(S.CorrecteurMPC(S.MPC_TP), scenario=ligne)
    r3 = S.simuler(S.CorrecteurMPC(S.MPC_CORRIGE), scenario=ligne)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3))
    _bandes(a)
    a.plot(r1["t"], r1["d"], color=COUL["MPC (lab)"], label="lab MPC without the distance constraints")
    a.plot(r2["t"], r2["d"], color=COUL["MPC (lab)"], ls="--", label="lab MPC with them")
    a.plot(r3["t"], r3["d"], color=COUL["MPC (fixed)"], label="fixed MPC (target 1.0 m)")
    a.axhline(0.8 + 0.5 / _gain(20), color="#555", lw=0.8, ls=":")
    a.text(20, 0.8 + 0.5 / _gain(20) + 0.04, f"0.8 + 0.5 / {_gain(20):.2f} = {0.8 + 0.5 / _gain(20):.2f} m",
           fontsize=8, color="#555")
    a.set_ylim(0, 2.0)
    a.set_xlabel("time (s)")
    a.set_ylabel("distance (m)")
    a.set_title("Leader in a straight line at 0.5 m/s")
    a.legend(loc="lower right", fontsize=8)
    N = np.arange(2, 61)
    k = np.array([_gain(n) for n in N])
    b.plot(N * S.DT, 0.8 + 0.5 / k, color=COUL["MPC (lab)"])
    b.axhline(S.D_MAX, color="#C0392B", lw=0.8, ls="--")
    b.plot([2.0], [0.8 + 0.5 / _gain(20)], "o", color=COUL["MPC (lab)"])
    b.annotate("lab: N = 20", (2.0, 0.8 + 0.5 / _gain(20)), textcoords="offset points", xytext=(8, -14),
               fontsize=8)
    b.set_xlabel("horizon N·Δt (s)")
    b.set_ylabel("steady distance behind a 0.5 m/s leader (m)")
    b.set_title("One held command: a longer horizon makes it trail more")
    _sauver(fig, "02_retard_mpc.png")


def _gain(N, final=10.0, dt=S.DT):
    """Equivalent proportional gain of the lab's MPC: best constant speed towards a fixed point = k * error."""
    w = np.ones(N)
    w[-1] = final
    t = dt * np.arange(1, N + 1)
    return float((w * t).sum() / (w * t * t).sum())


def comparaison():
    fig, axs = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for ax, nom in zip(axs, NOMS):
        r = _run(nom)
        _bandes(ax)
        ax.axhline(r["d_opt"], color="#777", lw=0.8, ls=":")
        ax.plot(r["t"], r["d"], color=COUL[nom], lw=1.4)
        b = S.bilan(r)
        ax.set_ylim(0, 1.9)
        ax.set_ylabel("m")
        ax.set_title(f"{nom}: target {r['d_opt']:.1f} m, mean {b['moyenne']:.2f} m, "
                     f"range {b['min']:.2f} to {b['max']:.2f} m, std {b['ecart_type']:.3f} m", loc="left",
                     fontsize=10)
    axs[-1].set_xlabel("time (s)")
    fig.suptitle("Distance between the robots over the same leader script", y=0.995)
    fig.tight_layout()
    _sauver(fig, "03_comparaison.png")


def trajectoires():
    fig, axs = plt.subplots(2, 2, figsize=(12, 9.5), sharex=True, sharey=True)
    for ax, nom in zip(axs.ravel(), NOMS):
        r = _run(nom)
        L, F = r["leader"], r["suiveur"]
        ax.plot(L[:, 0], L[:, 1], color=COUL["leader"], lw=1.2, label="leader")
        ax.plot(F[:, 0], F[:, 1], color=COUL[nom], lw=1.4, label=nom)
        for i in range(0, len(L), 500):
            ax.plot([L[i, 0], F[i, 0]], [L[i, 1], F[i, 1]], color="#AAA", lw=0.6)
        b = S.bilan(r)
        ax.set_title(f"{nom}: follower drives {b['distance_suiveur']:.1f} m", fontsize=10)
        ax.set_aspect("equal")
        ax.legend(loc="lower left", fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel("x (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("y (m)")
    fig.suptitle("Paths (grey: the cable every 5 s)", y=0.995)
    fig.tight_layout()
    _sauver(fig, "04_trajectoires.png")


def tableau():
    """Statistics with the leader's stop, as in the lab, against the report's values."""
    cles = (("moyenne", "mean"), ("min", "min"), ("max", "max"), ("ecart_type", "std"))
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.8))
    x = np.arange(len(NOMS))
    for ax, (cle, titre) in zip(axs, cles):
        vals = [S.bilan(_run(n, arret=True))[cle] for n in NOMS]
        ax.bar(x, vals, color=[COUL[n] for n in NOMS], width=0.65)
        for i, n in enumerate(NOMS):
            if n in S.RAPPORT:
                ax.plot([i - 0.38, i + 0.38], [S.RAPPORT[n][cle]] * 2, color="black", lw=2)
            ax.text(i, vals[i], f"{vals[i]:.2f}" if cle != "ecart_type" else f"{vals[i]:.3f}", ha="center",
                    va="bottom", fontsize=8)
        if cle in ("min", "max"):
            ax.axhline(S.D_MIN if cle == "min" else S.D_MAX, color="#C0392B", lw=0.8, ls="--")
        ax.set_xticks(x, [n.replace(" (", "\n(") for n in NOMS], fontsize=8)
        ax.set_title(f"distance: {titre} (m)")
    fig.suptitle("Simulation (bars) and lab measurements of the report (black lines); leader stops above 1.4 m",
                 y=1.02)
    _sauver(fig, "05_tableau.png")


ETAPES = (
    ("lab", S.MPC_TP),
    ("+ wrapped heading,\nsymmetric bounds", replace(S.MPC_TP, angle_continu=True, bornes_v=(-S.V_MAX, S.V_MAX),
                                                     bornes_w=(-S.W_MAX, S.W_MAX))),
    ("+ predicted leader", None),
    ("+ limits on the\nwhole horizon", None),
    ("+ 4 commands,\nno output filter", None),
    ("+ distance term,\ntarget 1.0 m", S.MPC_CORRIGE),
)


def _etapes():
    e = [ETAPES[0][1], ETAPES[1][1]]
    e.append(replace(e[1], predire_leader=True))
    e.append(replace(e[2], contrainte_horizon=True, marge=0.1, seuil_init=0.0))
    e.append(replace(e[3], blocs=4, filtre=1.0, r_delta=2.0))
    e.append(S.MPC_CORRIGE)
    return e


@lru_cache(None)
def _ablation():
    return [S.bilan(S.simuler(S.CorrecteurMPC(g))) for g in _etapes()]


def ablation():
    res = _ablation()
    noms = [e[0] for e in ETAPES]
    x = np.arange(len(noms))
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.6))
    a.bar(x - 0.2, [r["t_trop_pres"] for r in res], 0.4, color="#D68910", label="closer than 0.5 m")
    a.bar(x + 0.2, [r["t_trop_loin"] for r in res], 0.4, color="#C0392B", label="farther than 1.5 m")
    a.set_ylabel("time (s)")
    a.set_title("Time outside the cable limits")
    a.legend()
    b.bar(x, [r["rms"] for r in res], 0.6, color=COUL["MPC (fixed)"])
    for i, r in enumerate(res):
        b.text(i, r["rms"], f"{r['rms']:.3f}", ha="center", va="bottom", fontsize=8)
    b.set_ylabel("m")
    b.set_title("RMS distance error to the target")
    for ax in (a, b):
        ax.set_xticks(x, noms, fontsize=8, rotation=30, ha="right")
    fig.suptitle("From the lab's MPC to the fixed one, one change at a time (no leader stop)", y=1.01)
    _sauver(fig, "06_ablation.png")


PERIODES = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
RETARDS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def lenteur():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    for ax, (cle, vals, titre) in zip(axs, (("periode", PERIODES, "loop period (s), no delay"),
                                           ("retard", RETARDS, "delay of the command (s), period 0.1 s"))):
        for nom in NOMS:
            hors = []
            for v in vals:
                r = _run(nom, periode=v) if cle == "periode" else _run(nom, retard=v)
                b = S.bilan(r)
                hors.append(b["t_trop_pres"] + b["t_trop_loin"])
            ax.plot(vals, hors, "o-", color=COUL[nom], label=nom)
        ax.set_xlabel(titre)
        ax.set_title("time outside [0.5 m, 1.5 m]")
    axs[0].set_ylabel("s (run of 50 s)")
    axs[0].legend()
    _sauver(fig, "07_lenteur.png")


def poids():
    echelles = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 50.0)
    res = [S.bilan(S.simuler(S.CorrecteurMPC(replace(S.MPC_CORRIGE, q=(s, s, s))))) for s in echelles]
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot([r["distance_suiveur"] for r in res], [r["rms"] for r in res], "o", color=COUL["MPC (fixed)"])
    for s, r in zip(echelles, res):
        ax.annotate(f"q = {s:g}" + ("  (default)" if s == S.MPC_CORRIGE.q[0] else ""),
                    (r["distance_suiveur"], r["rms"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    for nom in ("P", "PI"):
        b = S.bilan(_run(nom))
        ax.plot(b["distance_suiveur"], b["rms"], "s", color=COUL[nom])
        ax.annotate(nom, (b["distance_suiveur"], b["rms"]), textcoords="offset points", xytext=(6, -10), fontsize=8)
    L = _run("P")["leader"]
    ax.set_xlabel(f"distance driven by the follower (m); the leader drives "
                  f"{np.sum(np.hypot(*np.diff(L[:, :2], axis=0).T)):.1f} m")
    ax.set_ylabel("RMS distance error (m)")
    ax.set_title("Fixed MPC: weight on the point behind the leader")
    _sauver(fig, "08_poids.png")


def observateur():
    K = O.observateur()
    e = O.erreur_estimation(K, n=8)
    e_libre = O.erreur_estimation(np.zeros((3, 1)), n=30)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8))
    for i, c in enumerate(("#2F6DB5", "#2E9E5B", "#D68910")):
        a.plot(e_libre[:, i], "o-", ms=3, color=c, label=f"x{i + 1}")
        b.plot(e[:, i], "o-", ms=3, color=c, label=f"x{i + 1}")
    a.set_title("Without correction: error of a copy of the model")
    b.set_title("Observer, poles 0.1, 0.1, 0.1")
    for ax in (a, b):
        ax.set_xlabel("step k")
        ax.legend()
    a.set_ylabel("estimation error")
    _sauver(fig, "09_observateur.png")


def capture_appli():
    import app_suivi
    app = app_suivi.Appli()
    app.geometry("1600x900+0+0")
    app.after(400, lambda: app.lancer())

    def prendre():
        from PIL import ImageGrab
        app.update()
        x, y = app.winfo_rootx(), app.winfo_rooty()
        img = ImageGrab.grab((x, y, x + app.winfo_width(), y + app.winfo_height()))
        DOSSIER.mkdir(parents=True, exist_ok=True)
        img.save(DOSSIER / "10_appli.png")
        print("   10_appli.png")
        app.quitter()
    app.after(16000, prendre)
    app.mainloop()


# ---------------------------------------------------------------- realism: acceleration limits and noise

REALISTES = ("P", "PI", "MPC (fixed)", "MPC (realistic)")
GRAINES = range(5)


def _hors(b):
    return b["t_trop_pres"] + b["t_trop_loin"]


def acceleration():
    """Time outside the limits and spread of the distance against the acceleration limit, no noise."""
    accels = (0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.3))
    for nom in REALISTES:
        hors, std = [], []
        for av in accels:
            lim = (av, 3 * av)
            c = (S.CorrecteurMPC(replace(S.MPC_REALISTE, accel=lim)) if nom == "MPC (realistic)"
                 else _faire(nom))
            r = S.bilan(S.simuler(c, accel=lim))
            hors.append(_hors(r))
            std.append(r["ecart_type"])
        lab = "MPC (realistic), told the limit" if nom == "MPC (realistic)" else nom
        a.plot(accels, hors, "o-", color=COUL[nom], label=lab)
        b.plot(accels, std, "o-", color=COUL[nom], label=lab)
    for ax in (a, b):
        ax.set_xlabel("acceleration limit of both robots (m/s², and 3× that in rad/s²)")
        ax.axvline(S.ACCEL_LISSEUR[0], color="#777", lw=0.8, ls=":")
    a.set_ylabel("s (run of 50 s)")
    a.set_title("Time outside [0.5 m, 1.5 m]")
    b.set_ylabel("m")
    b.set_yscale("log")
    b.set_title("Standard deviation of the distance")
    a.legend()
    _sauver(fig, "11_acceleration.png")


def bruit():
    """Roughness of the command and spread of the distance against the measurement noise, no acceleration limit."""
    sigmas = (0.0, 0.005, 0.01, 0.02, 0.03, 0.04)
    variantes = (("P", "P"), ("PI", "PI"), ("MPC (fixed)", "fixed MPC, speed from 2 poses"),
                 ("MPC (realistic)", "fixed MPC, speed from 4 poses"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.3))
    for nom, lab in variantes:
        agit, std = [], []
        for sg in sigmas:
            c = lambda: (S.CorrecteurMPC(replace(S.MPC_CORRIGE, fenetre_vitesse=4)) if nom == "MPC (realistic)"
                         else _faire(nom))
            bs = [S.bilan(S.simuler(c(), bruit=(sg, sg), graine=g)) for g in range(3)]
            agit.append(np.mean([x["agitation_v"] for x in bs]))
            std.append(np.mean([x["ecart_type"] for x in bs]))
        a.plot(np.array(sigmas) * 100, agit, "o-", color=COUL[nom], label=lab)
        b.plot(np.array(sigmas) * 100, std, "o-", color=COUL[nom], label=lab)
    for ax in (a, b):
        ax.set_xlabel("noise on x, y (cm) and on the yaw (×0.01 rad), standard deviation")
        ax.axvline(S.BRUIT_LIDAR[0] * 100, color="#777", lw=0.8, ls=":")
    a.set_ylabel("m/s²")
    a.set_title("Roughness of v: std of its change per period / Δt")
    b.set_ylabel("m")
    b.set_title("Standard deviation of the distance")
    a.legend()
    _sauver(fig, "12_bruit.png")


def realisme():
    """The four followers with both: acceleration limited to 0.3 m/s^2 and 2 cm / 0.02 rad of noise."""
    kw = dict(accel=S.ACCEL_LISSEUR, bruit=S.BRUIT_LIDAR)
    fig, axs = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for ax, nom in zip(axs, REALISTES):
        r = S.simuler(_faire(nom), graine=0, **kw)
        hors = [_hors(S.bilan(S.simuler(_faire(nom), graine=g, **kw))) for g in GRAINES]
        _bandes(ax)
        ax.axhline(r["d_opt"], color="#777", lw=0.8, ls=":")
        ax.plot(r["t"], r["d"], color=COUL[nom], lw=1.2)
        b = S.bilan(r)
        ax.set_ylim(0, 2.9)
        ax.set_ylabel("m")
        ax.set_title(f"{nom}: range {b['min']:.2f} to {b['max']:.2f} m, std {b['ecart_type']:.3f} m; "
                     f"outside the limits {np.mean(hors):.1f} s on average over {len(GRAINES)} noise draws",
                     loc="left", fontsize=10)
    axs[-1].set_xlabel("time (s)")
    fig.suptitle("Acceleration limited to 0.3 m/s² and 0.9 rad/s², noise 2 cm and 0.02 rad", y=0.995)
    fig.tight_layout()
    _sauver(fig, "13_realisme.png")


# ---------------------------------------------------------------- observer of the leader's speed

def leader_mesure(accel=S.ACCEL_LISSEUR, bruit=S.BRUIT_LIDAR, graine=0):
    """The leader alone on its script: times, measured poses every DT, and its true (v, omega) at those times."""
    rng = np.random.default_rng(graine)
    L, vL = np.zeros(3), np.zeros(2)
    T, P, V = [], [], []
    k = int(round(S.DT / S.PAS))
    for i in range(int(round(S.duree_scenario() / S.PAS))):
        if i % k == 0:
            T.append(i * S.PAS)
            P.append(S.mesure(L, bruit, rng))
            V.append(vL.copy())
        vL = S.rampe(vL, np.array(S.joystick(i * S.PAS)), accel, S.PAS)
        L = S.avancer(L, *vL, S.PAS)
    return np.array(T), np.array(P), np.array(V)


def estimer(est, T, P):
    return np.array([est.mettre_a_jour(t, p) for t, p in zip(T, P)])


def erreur_estimateur(fabrique, bruit, graines=GRAINES):
    """RMS error of (v, omega) after t = 2 s, mean over the noise draws."""
    err = []
    for g in graines:
        T, P, V = leader_mesure(bruit=bruit, graine=g)
        m = T >= 2.0
        err.append(np.sqrt(((estimer(fabrique(), T, P)[m] - V[m]) ** 2).mean(0)))
    return np.mean(err, 0)


POLES_OBS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
ESTIMATEURS = {"2 poses": (lambda: S.EstimateurPoses(2), "#8E44AD"),
               "4 poses": (lambda: S.EstimateurPoses(4), "#D68910"),
               "Kalman": (lambda: O.EstimateurLeader("kalman", sigma_mes=S.BRUIT_LIDAR), "#C0392B")}


def observateur_leader():
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.38)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    for bruit, ls, lab in (((0.0, 0.0), "--", "no noise"), (S.BRUIT_LIDAR, "-", "noise 2 cm, 0.02 rad")):
        e = np.array([erreur_estimateur(lambda p=p: O.EstimateurLeader("place", pole=p), bruit) for p in POLES_OBS])
        for i, ax in enumerate(axs):
            ax.plot(POLES_OBS, e[:, i], "o" + ls, color=COUL["P"], label=f"poles placed, {lab}")
        for nom, (fab, c) in ESTIMATEURS.items():
            ee = erreur_estimateur(fab, bruit)
            for i, ax in enumerate(axs):
                ax.axhline(ee[i], color=c, ls=ls, lw=1.2, label=f"{nom}, {lab}")
    axs[0].set_ylabel("RMS error of v (m/s)")
    axs[1].set_ylabel("RMS error of ω (rad/s)")
    for ax in axs:
        ax.set_xlabel("pole of each coordinate's observer (both poles)")
        ax.set_ylim(bottom=0)
    axs[0].set_title("Leader's speed")
    axs[1].set_title("Leader's turn rate")
    axs[1].legend(fontsize=7, ncol=2, loc="upper left")
    b = fig.add_subplot(gs[1, :])
    T, P, V = leader_mesure(graine=0)
    m = (T >= 14) & (T <= 30)
    b.plot(T[m], V[m, 0], color="#333", lw=2.2, label="true speed")
    for nom, fab, c in (("2 poses", ESTIMATEURS["2 poses"][0], "#8E44AD"),
                        ("poles at 0.6", lambda: O.EstimateurLeader("place", pole=0.6), COUL["P"]),
                        ("Kalman", ESTIMATEURS["Kalman"][0], "#C0392B")):
        b.plot(T[m], estimer(fab(), T, P)[m, 0], color=c, lw=1.1, label=nom)
    b.set_xlabel("time (s)")
    b.set_ylabel("v (m/s)")
    b.set_title("Leader's speed estimated from noisy poses (acceleration 0.3 m/s², noise 2 cm and 0.02 rad)",
                loc="left", fontsize=10)
    b.legend(ncol=4, fontsize=8, loc="lower right")
    _sauver(fig, "14_observateur_leader.png")


# ---------------------------------------------------------------- robustness (python robustesse.py first)

def _taux_par_classe(d, nom, cle, bords):
    """Success rate of follower `nom` in each class of the drawn quantity `cle`."""
    m = d["suiveur"] == nom
    x, ok = d[cle][m], d["reussi"][m]
    centres, taux = [], []
    for a, b in zip(bords[:-1], bords[1:]):
        k = (x >= a) & (x < b + 1e-12)
        centres.append((a + b) / 2)
        taux.append(100 * ok[k].mean() if k.any() else np.nan)
    return centres, taux


def robustesse():
    if not R.FICHIER.exists():
        print("   no", R.FICHIER.name, "- run python robustesse.py first")
        return
    d = R.lire()
    res = R.resume(d)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
    for ax, (cle, bords, titre, echelle) in zip(axs, (
            ("accel", np.linspace(*R.ACCEL, 5), "acceleration limit (m/s²)", 1),
            ("retard", np.linspace(*R.RETARD, 5), "command delay (s)", 1),
            ("bruit", np.linspace(*R.BRUIT, 5), "sensor noise (cm, and ×0.01 rad)", 100))):
        for nom in R.SUIVEURS:
            c, t = _taux_par_classe(d, nom, cle, bords)
            ax.plot(np.array(c) * echelle, t, "o-", color=COUL[nom], label=nom)
        ax.set_xlabel(titre)
        ax.set_ylim(-3, 103)
    axs[0].set_ylabel("draws that stay within [0.5 m, 1.5 m] (%)")
    axs[0].legend(fontsize=8)
    n = res["P"]["n"]
    fig.suptitle(f"Success rate over {n} random 30 s situations, by class of each drawn quantity", y=1.0)
    _sauver(fig, "15_robustesse.png")

    fig, ax = plt.subplots(figsize=(12, 4.6))
    rng = np.random.default_rng(0)
    for i, nom in enumerate(R.SUIVEURS):
        m = d["suiveur"] == nom
        for cle, dx in (("min", -0.17), ("max", 0.17)):
            y = d[cle][m]
            ax.scatter(i + dx + rng.uniform(-0.08, 0.08, len(y)), np.minimum(y, 3.95), s=7, alpha=0.5,
                       color=COUL[nom], edgecolors="none")
        r = res[nom]
        ax.text(i, 4.1, f"{100 * r['reussite']:.0f} % succeed", ha="center", fontsize=9, color=COUL[nom])
    _bandes(ax)
    ax.axhspan(2.0, 4.35, color="#C0392B", alpha=0.08, lw=0)
    ax.set_xticks(range(len(R.SUIVEURS)))
    ax.set_xticklabels([f"{nom}\nmin   max" for nom in R.SUIVEURS])
    ax.set_ylim(0, 4.35)
    ax.set_ylabel("distance (m); values above 4 m drawn at 4 m")
    ax.set_title("Closest and farthest distance of each draw (left and right column of each follower)")
    _sauver(fig, "16_robustesse_extremes.png")


TOUTES = (scenario, retard_mpc, comparaison, trajectoires, tableau, ablation, lenteur, poids, observateur,
          acceleration, bruit, realisme, observateur_leader, robustesse)

if __name__ == "__main__":
    demandees = sys.argv[1:]
    for f in TOUTES + (capture_appli,):
        if (not demandees and f is not capture_appli) or f.__name__ in demandees:
            print(f.__name__)
            f()
