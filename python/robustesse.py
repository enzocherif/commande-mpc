"""Robustness study: every follower on many random situations (README section 13).

    python robustesse.py            # 200 draws, written to ../docs/robustesse.csv (about 25 min on 8 cores)
    python robustesse.py 20         # fewer draws, for a quick look

Each draw picks a random 30 s leader path (straight lines, curves, stops, half-turns on the spot), an acceleration
limit, a sensor noise and a command delay. The same draw is played by the five followers.
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import suivi as S

FICHIER = Path(__file__).resolve().parent.parent / "docs" / "robustesse.csv"
DUREE = 30.0
N_TIRAGES = 200
ACCEL = (0.15, 1.0)          # m/s^2, uniform; omega: 3 times that in rad/s^2
BRUIT = (0.0, 0.04)          # m on x, y and rad on the yaw, uniform
RETARD = (0.0, 0.3)          # s, uniform
SUIVEURS = ("P", "PI", "MPC (lab)", "MPC (fixed)", "MPC (realistic)")
COLONNES = ("graine", "suiveur", "accel", "bruit", "retard", "demi_tours", "reussi", "hors", "min", "max",
            "ecart_type", "rms", "agitation_v", "echecs", "calcul_ms")


def scenario_aleatoire(rng, duree=DUREE):
    """Random joystick script: (duration s, v m/s, omega rad/s) segments, within the stick's 0.5 m/s and 90 deg/s.
    It starts with 1 s at rest, like the lab's runs."""
    segments = [(1.0, 0.0, 0.0)]
    total = 1.0
    while total < duree:
        genre = rng.choice(["ligne", "virage", "arret", "demi_tour"], p=[0.35, 0.35, 0.15, 0.15])
        if genre == "ligne":
            seg = (rng.uniform(1.0, 4.0), rng.uniform(0.2, S.JOY_V), 0.0)
        elif genre == "virage":
            seg = (rng.uniform(1.0, 4.0), rng.uniform(0.2, S.JOY_V), rng.choice([-1, 1]) * rng.uniform(0.3, 1.2))
        elif genre == "arret":
            seg = (rng.uniform(1.0, 3.0), 0.0, 0.0)
        else:                                       # 180 deg on the spot at full stick
            seg = (2.0, 0.0, rng.choice([-1, 1]) * S.JOY_W)
        seg = (min(seg[0], duree - total),) + seg[1:]
        segments.append(tuple(float(x) for x in seg))
        total += seg[0]
    return tuple(segments)


def tirage(graine):
    """One random situation; the same seed gives the same situation."""
    rng = np.random.default_rng(10_000 + graine)
    a = rng.uniform(*ACCEL)
    b = rng.uniform(*BRUIT)
    return {"scenario": scenario_aleatoire(rng), "accel": (a, 3 * a), "bruit": (b, b),
            "retard": round(rng.uniform(*RETARD) / S.PAS) * S.PAS}


def correcteur(nom, accel):
    if nom == "P":
        return S.CorrecteurP()
    if nom == "PI":
        return S.CorrecteurPI()
    if nom == "MPC (lab)":
        return S.CorrecteurMPC(S.MPC_TP)
    if nom == "MPC (fixed)":
        return S.CorrecteurMPC(S.MPC_CORRIGE)
    return S.CorrecteurMPC(S.replace(S.MPC_REALISTE, accel=accel))      # told the robots' limit


def essai(graine):
    """The five followers on draw `graine`; one row per follower."""
    tir = tirage(graine)
    demi_tours = sum(1 for d, v, w in tir["scenario"] if v == 0 and abs(w) == S.JOY_W)
    lignes = []
    for nom in SUIVEURS:
        r = S.simuler(correcteur(nom, tir["accel"]), scenario=tir["scenario"], accel=tir["accel"],
                      bruit=tir["bruit"], retard=tir["retard"], graine=graine)
        b = S.bilan(r)
        hors = b["t_trop_pres"] + b["t_trop_loin"]
        lignes.append({"graine": graine, "suiveur": nom, "accel": tir["accel"][0], "bruit": tir["bruit"][0],
                       "retard": tir["retard"], "demi_tours": demi_tours, "reussi": int(hors == 0.0),
                       "hors": hors, "min": b["min"], "max": b["max"], "ecart_type": b["ecart_type"],
                       "rms": b["rms"], "agitation_v": b["agitation_v"], "echecs": b.get("echecs", 0),
                       "calcul_ms": b.get("calcul_moyen_ms", 0.0)})
    return lignes


def calculer(n=N_TIRAGES, fichier=FICHIER, processus=None):
    processus = processus or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    lignes = []
    with ProcessPoolExecutor(processus) as pool:
        for k, res in enumerate(pool.map(essai, range(n)), 1):
            lignes.extend(res)
            if k % 10 == 0 or k == n:
                print(f"  {k}/{n} draws, {time.time() - t0:.0f} s", flush=True)
    fichier.parent.mkdir(parents=True, exist_ok=True)
    with open(fichier, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLONNES)
        w.writeheader()
        for l in lignes:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in l.items()})
    return lignes


def lire(fichier=FICHIER):
    """The results as a dict of arrays, one entry per column."""
    with open(fichier, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    return {c: np.array([l[c] if c == "suiveur" else float(l[c]) for l in lignes]) for c in COLONNES}


def resume(d):
    """Per follower: success rate (with a 95 % Wilson interval), worst distances, median spread."""
    out = {}
    for nom in SUIVEURS:
        m = d["suiveur"] == nom
        n, k = int(m.sum()), int(d["reussi"][m].sum())
        p = k / n
        z = 1.96
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        out[nom] = {"n": n, "reussite": p, "ic": (c - h, c + h), "min": float(d["min"][m].min()),
                    "max": float(d["max"][m].max()), "std_mediane": float(np.median(d["ecart_type"][m])),
                    "hors_moyen": float(d["hors"][m].mean()), "calcul_ms": float(d["calcul_ms"][m].mean())}
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_TIRAGES
    calculer(n)
    for nom, r in resume(lire()).items():
        print(f"{nom:16s} success {100 * r['reussite']:5.1f} %  [{100 * r['ic'][0]:.0f}, {100 * r['ic'][1]:.0f}]  "
              f"min {r['min']:.2f}  max {r['max']:.2f}  median std {r['std_mediane']:.3f}  "
              f"mean time out {r['hors_moyen']:.2f} s  {r['calcul_ms']:.1f} ms")
