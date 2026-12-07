"""Leader and follower joined by a cable: P, PI and MPC followers — user interface.

    python app_suivi.py

Left column: the follower's controller, the leader (scripted run or driven with the keyboard), the leader's
stop above 1.4 m, the robots' acceleration limit and the sensor noise, how slow the computer is (loop period,
delay), the target distance and the MPC horizon.
Centre: the two robots seen from above, the cable coloured by its state, and for the MPC its predicted path.
Right: the distance between the robots and the follower's commands.
"""
from __future__ import annotations

import math
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

import suivi as S

ICI = Path(__file__).parent
SORTIE = ICI / "resultats"

# ------------------------------------------------------------------ palette: a motion-capture room at night
SOL = "#11161C"           # floor
PANNEAU = "#19212A"
CADRE = "#26323F"
SURVOL = "#34475A"
LEADER = "#E8E3D6"
SUIVEUR = "#4FC3F7"
PREDIT = "#B39DDB"
CABLE_OK = "#66BB6A"
CABLE_ALERTE = "#FFB74D"
CABLE_HORS = "#EF5350"
TEXTE = "#E8EDF2"
DISCRET = "#8E9BA8"
F = "Bahnschrift"

CORRECTEURS = {
    "P": ("v = 10 (d − 1 m), ω = 10 × bearing error. proportional_control.py", S.CorrecteurP),
    "PI": ("PI on distance and bearing, Kp = 4, Ki = 1, |v| ≤ 1, |ω| ≤ 2. pi_control.py", S.CorrecteurPI),
    "MPC lab": ("mpc_control_law.py: one command held 2 s, fixed target 0.8 m behind the leader, "
                "limits on the next step only", lambda: S.CorrecteurMPC(S.MPC_TP)),
    "MPC fixed": ("Predicted leader, limits over the whole horizon, 4 commands, wrapped heading, "
                  "target 1 m", lambda: S.CorrecteurMPC(S.MPC_CORRIGE)),
    "MPC real": ("The fixed MPC that also knows the robots' acceleration limit (when it is on) and "
                 "estimates the leader's speed over 4 poses",
                 lambda: S.CorrecteurMPC(S.MPC_REALISTE)),
}
# how the fixed and realistic MPCs estimate the leader's speed: (estimateur, fenetre_vitesse)
ESTIMATIONS = {"2 poses": ("poses", 2), "4 poses": ("poses", 4), "Observer": ("place", 2), "Kalman": ("kalman", 2)}
VITESSES = {"×½": 0.5, "×1": 1.0, "×2": 2.0, "×4": 4.0}
DEMI_VUE = 2.6            # half width of the floor shown (m)
FENETRE = 30.0            # seconds shown in the plots when driving with the keyboard
TOUCHES = {"Up": (1, 0), "w": (1, 0), "z": (1, 0), "Down": (-1, 0), "s": (-1, 0),
           "Left": (0, 1), "a": (0, 1), "q": (0, 1), "Right": (0, -1), "d": (0, -1)}


class Appli(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("Leader and follower joined by a cable")
        self.geometry("1400x820")
        self.minsize(1100, 680)
        self.after(0, self._agrandir)
        self.configure(fg_color=SOL)
        self.sim: S.Simulation | None = None
        self.lecture = True
        self.anim_id = None
        self.t_reel = None
        self.appuyees: set[str] = set()

        gauche = ctk.CTkScrollableFrame(self, width=310, fg_color=PANNEAU, corner_radius=12)
        gauche.pack(side="left", fill="y", padx=(12, 6), pady=12)
        droite = ctk.CTkFrame(self, fg_color=SOL)
        droite.pack(side="left", fill="both", expand=True, padx=(6, 12), pady=12)
        self._commandes(gauche)
        self._figures(droite)
        self._barre(droite)
        self.protocol("WM_DELETE_WINDOW", self.quitter)
        self.bind("<space>", lambda e: self.basculer_lecture())
        for touche in TOUCHES:
            self.bind_all(f"<KeyPress-{touche}>", self._touche, add="+")
            self.bind_all(f"<KeyRelease-{touche}>", self._touche, add="+")
        self.lancer()

    def mainloop(self, *args, **kwargs):
        # the animation starts once the window is up: customtkinter runs an update() before its main loop
        self.anim_id = self.after(300, self._image_suivante)
        super().mainloop(*args, **kwargs)
        try:
            self.destroy()
        except tk.TclError:
            pass

    def _agrandir(self) -> None:
        try:
            self.state("zoomed")
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)
            except tk.TclError:
                pass

    # ------------------------------------------------------------------------------------------------ widgets
    def _titre(self, p, texte):
        ctk.CTkLabel(p, text=texte, font=(F, 15, "bold"), text_color=TEXTE, anchor="w").pack(
            fill="x", padx=10, pady=(10, 2))

    def _note(self, p, texte=""):
        n = ctk.CTkLabel(p, text=texte, font=(F, 12), text_color=DISCRET, anchor="w", justify="left",
                         wraplength=290)
        n.pack(fill="x", padx=12)
        return n

    def _curseur(self, p, titre, de, a, pas, v0, fmt):
        cadre = ctk.CTkFrame(p, fg_color="transparent")
        cadre.pack(fill="x", padx=10, pady=2)
        ctk.CTkLabel(cadre, text=titre, font=(F, 13), text_color=DISCRET, width=110, anchor="w").pack(side="left")
        val = ctk.CTkLabel(cadre, text="", font=(F, 13, "bold"), text_color=TEXTE, width=56, anchor="e")
        val.pack(side="right")
        var = tk.DoubleVar(value=v0)

        def maj(_=None):
            val.configure(text=fmt.format(var.get()))
        s = ctk.CTkSlider(cadre, from_=de, to=a, number_of_steps=int(round((a - de) / pas)), variable=var,
                          command=maj, button_color=TEXTE, progress_color=CADRE)
        s.pack(side="left", fill="x", expand=True, padx=4)
        s.bind("<ButtonRelease-1>", lambda e: self._reglage_change())
        cadre.var = var
        maj()
        return cadre

    def _case(self, p, texte, cmd, coche=False):
        c = ctk.CTkCheckBox(p, text=texte, font=(F, 13), text_color=TEXTE, fg_color=SUIVEUR, hover_color=SURVOL,
                            border_color=DISCRET, command=cmd)
        if coche:
            c.select()
        c.pack(fill="x", padx=12, pady=(4, 0))
        return c

    def _commandes(self, p) -> None:
        self._titre(p, "Follower")
        self.choix = ctk.CTkSegmentedButton(p, values=list(CORRECTEURS), font=(F, 13),
                                            command=lambda _: self._correcteur_change(),
                                            selected_color=CADRE, selected_hover_color=SURVOL, unselected_color=SOL)
        self.choix.set("MPC lab")
        self.choix.pack(fill="x", padx=10, pady=4)
        self.desc = self._note(p)

        self._titre(p, "Leader")
        self.mode = ctk.CTkSegmentedButton(p, values=["Script", "Keyboard"], font=(F, 13),
                                           command=lambda _: self.lancer(), selected_color=CADRE,
                                           selected_hover_color=SURVOL, unselected_color=SOL)
        self.mode.set("Script")
        self.mode.pack(fill="x", padx=10, pady=4)
        self._note(p, "Script: the same 50 s run for every follower. Keyboard: arrows (or ZQSD / WASD) drive "
                      "the leader at up to 0.5 m/s and 90°/s.")
        self.arret = self._case(p, "Leader stops above 1.4 m (until 1.1 m)", self._reglage_change)

        self._titre(p, "Robots")
        self.limite = self._case(p, "Limit the acceleration", self._reglage_change)
        self.accel = self._curseur(p, "acceleration", 0.1, 1.0, 0.05, S.ACCEL_LISSEUR[0], "{:.2f} m/s²")
        self.bruit = self._curseur(p, "sensor noise", 0.0, 4.0, 0.5, 0.0, "{:.1f} cm")
        self._note(p, "Both robots reach a new speed at the acceleration given, and 3 times that in rad/s². "
                      "The noise is added to the measured x, y (cm) and yaw (cm → ×0.01 rad).")

        self._titre(p, "Computer")
        self.periode = self._curseur(p, "loop period", 0.1, 0.5, 0.05, 0.1, "{:.2f} s")
        self.retard = self._curseur(p, "delay", 0.0, 0.5, 0.05, 0.0, "{:.2f} s")
        self._note(p, "The lab's loop runs every 0.1 s. A slow computer stretches the period or delays the "
                      "command.")

        self._titre(p, "Settings")
        self.cible = self._curseur(p, "target distance", 0.6, 1.3, 0.05, 0.8, "{:.2f} m")
        self.horizon = self._curseur(p, "MPC horizon N", 4, 40, 4, 20, "{:.0f}")
        ctk.CTkLabel(p, text="Leader's speed, for the fixed and realistic MPC", font=(F, 13), text_color=DISCRET,
                     anchor="w").pack(fill="x", padx=12, pady=(6, 0))
        self.estimation = ctk.CTkSegmentedButton(p, values=list(ESTIMATIONS), font=(F, 13),
                                                 command=lambda _: self._reglage_change(), selected_color=CADRE,
                                                 selected_hover_color=SURVOL, unselected_color=SOL)
        self.estimation.pack(fill="x", padx=10, pady=4)
        self._note(p, "Fitted on the last 2 or 4 poses, or an observer per coordinate: poles placed at 0.6, "
                      "or a Kalman filter tuned for 2 cm of noise.")
        ctk.CTkButton(p, text="Restart", command=self.lancer, font=(F, 14), fg_color="#2E7D5B",
                      hover_color="#3A9A70", height=38).pack(fill="x", padx=10, pady=(12, 6))
        self._defaut_cible()

    def _figures(self, p) -> None:
        cadre = ctk.CTkFrame(p, fg_color=PANNEAU, corner_radius=12)
        cadre.pack(fill="both", expand=True)
        fig = Figure(facecolor=PANNEAU)
        self.fig = fig
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], left=0.04, right=0.98, top=0.95, bottom=0.08,
                              wspace=0.16, hspace=0.32)
        ax = fig.add_subplot(gs[:, 0])
        self.ax = ax
        ax.set_facecolor(SOL)
        ax.set_aspect("equal")
        ax.tick_params(colors=DISCRET, labelsize=8)
        for s in ax.spines.values():
            s.set_color(CADRE)
        ax.grid(color="#222C36", lw=0.8)
        self.trace_L, = ax.plot([], [], color=LEADER, lw=1, alpha=0.35)
        self.trace_F, = ax.plot([], [], color=SUIVEUR, lw=1, alpha=0.45)
        self.cable, = ax.plot([], [], lw=2.5, solid_capstyle="round", zorder=3)
        self.pred, = ax.plot([], [], ":", color=PREDIT, lw=1.6, zorder=4)
        self.cible_pts, = ax.plot([], [], "x", color=PREDIT, ms=4, alpha=0.7, zorder=4)
        self.leader_pred, = ax.plot([], [], ".", color=LEADER, ms=3, alpha=0.4, zorder=4)
        self.robots = []
        for c in (LEADER, SUIVEUR):
            disque = Circle((0, 0), 0.17, fc=SOL, ec=c, lw=2, zorder=5)
            ax.add_patch(disque)
            cap, = ax.plot([], [], color=c, lw=2, zorder=6)
            self.robots.append((disque, cap))
        self.txt_g = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", color=TEXTE, fontsize=10,
                             fontfamily=F, linespacing=1.5)
        self.txt_d = ax.text(0.98, 0.98, "", transform=ax.transAxes, va="top", ha="right", color=TEXTE,
                             fontsize=10, fontfamily=F, linespacing=1.5)
        ax.text(0.02, 0.02, "light: leader   blue: follower   dotted: MPC prediction   ×: MPC target",
                transform=ax.transAxes, color=DISCRET, fontsize=8, fontfamily=F)

        self.ax_d = fig.add_subplot(gs[0, 1])
        self.ax_u = fig.add_subplot(gs[1, 1], sharex=self.ax_d)
        for a, titre in ((self.ax_d, "Distance between the robots (m)"), (self.ax_u, "Follower commands")):
            a.set_facecolor(SOL)
            a.tick_params(colors=DISCRET, labelsize=8)
            for s in a.spines.values():
                s.set_color(CADRE)
            a.grid(color="#222C36", lw=0.8)
            a.set_title(titre, color=TEXTE, fontsize=10, loc="left", fontfamily=F)
        a = self.ax_d
        a.axhspan(0, S.D_MIN, color=CABLE_HORS, alpha=0.12, lw=0)
        a.axhspan(S.D_MAX, 2.5, color=CABLE_HORS, alpha=0.12, lw=0)
        a.axhline(S.D_SECU, color=CABLE_ALERTE, lw=0.8, ls="--")
        self.ligne_cible = a.axhline(1.0, color=DISCRET, lw=0.8, ls=":")
        a.set_ylim(0, 2.0)
        self.courbe_d, = a.plot([], [], color=SUIVEUR, lw=1.5)
        self.courbe_v, = self.ax_u.plot([], [], color=SUIVEUR, lw=1.3, label="v (m/s)")
        self.courbe_w, = self.ax_u.plot([], [], color=CABLE_ALERTE, lw=1.1, label="ω (rad/s)")
        self.ax_u.set_ylim(-3.3, 3.3)
        self.ax_u.set_xlabel("time (s)", color=DISCRET, fontsize=9)
        leg = self.ax_u.legend(loc="lower left", fontsize=8, frameon=False, ncol=2)
        for t in leg.get_texts():
            t.set_color(TEXTE)
        self.canvas = FigureCanvasTkAgg(fig, master=cadre)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)
        # blitting: everything that moves is drawn over a saved background; the whole figure is redrawn only
        # when the floor view re-centres, the time window scrolls or the window is resized
        self.animes = [self.trace_L, self.trace_F, self.cable, self.pred, self.cible_pts, self.leader_pred,
                       *[a for paire in self.robots for a in paire], self.txt_g, self.txt_d, self.courbe_d,
                       self.courbe_v, self.courbe_w]
        for a in self.animes:
            a.set_animated(True)
        self.fond = None
        self.centre = None
        self.canvas.mpl_connect("draw_event", self._apres_dessin)

    def _apres_dessin(self, _evt=None) -> None:
        self.fond = self.canvas.copy_from_bbox(self.fig.bbox)
        for a in self.animes:
            self.fig.draw_artist(a)

    def _barre(self, p) -> None:
        bas = ctk.CTkFrame(p, fg_color="transparent")
        bas.pack(fill="x", pady=(8, 0))
        self.bouton_lecture = ctk.CTkButton(bas, text="Pause", width=110, command=self.basculer_lecture,
                                            font=(F, 14), fg_color=CADRE, hover_color=SURVOL)
        self.bouton_lecture.pack(side="left")
        self.lab_t = ctk.CTkLabel(bas, text="", font=(F, 13, "bold"), text_color=TEXTE, width=150)
        self.lab_t.pack(side="left", padx=10)
        self.vitesse = ctk.CTkSegmentedButton(bas, values=list(VITESSES), font=(F, 13), width=180,
                                              selected_color=CADRE, unselected_color=PANNEAU)
        self.vitesse.set("×1")
        self.vitesse.pack(side="left", padx=6)
        ctk.CTkButton(bas, text="Save figure", width=124, command=self.sauver, font=(F, 13), fg_color=CADRE,
                      hover_color=SURVOL).pack(side="right")

    # ------------------------------------------------------------------------------------------------ actions
    def _defaut_cible(self) -> None:
        nom = self.choix.get()
        self.desc.configure(text=CORRECTEURS[nom][0])
        self.cible.var.set(0.8 if nom == "MPC lab" else 1.0)
        self.horizon.var.set(20)
        self.estimation.set("4 poses" if nom == "MPC real" else "2 poses")
        for c in (self.cible, self.horizon):
            c.winfo_children()[1].configure(text=("{:.2f} m" if c is self.cible else "{:.0f}").format(c.var.get()))

    def _nouveau_correcteur(self):
        nom = self.choix.get()
        c = CORRECTEURS[nom][1]()
        d = round(self.cible.var.get(), 2)
        if isinstance(c, S.CorrecteurMPC):
            g = c.reglages
            n = int(round(self.horizon.var.get()))
            g = replace(g, d_opt=d, horizon=n, blocs=min(g.blocs, n))
            if nom == "MPC real":                                    # its model has the robots' limit
                g = replace(g, accel=self._accel())
            if g.predire_leader:
                est, n_poses = ESTIMATIONS[self.estimation.get()]
                g = replace(g, estimateur=est, fenetre_vitesse=n_poses)
            c = S.CorrecteurMPC(g)
        else:
            c.d_opt = d
        return c

    def _accel(self):
        if not self.limite.get():
            return None
        a = round(self.accel.var.get(), 2)
        return (a, round(3 * a, 2))

    def _bruit(self):
        b = round(self.bruit.var.get(), 1) / 100
        return (b, b)

    def _correcteur_change(self) -> None:
        self._defaut_cible()
        self._reglage_change()

    def _reglage_change(self) -> None:
        if self.sim is not None and self.mode.get() == "Keyboard" and \
                abs(self.periode.var.get() - self.sim.periode) < 1e-9 and \
                abs(self.retard.var.get() - self.sim.retard) < 1e-9:
            self.sim.remplacer(self._nouveau_correcteur())       # keep driving, new follower
            self.sim.arret_leader = bool(self.arret.get())
            self.sim.accel, self.sim.bruit = self._accel(), self._bruit()
            self.ligne_cible.set_ydata([self.cible.var.get()] * 2)
            self.fond = None
            return
        self.lancer()

    def lancer(self) -> None:
        clavier = self.mode.get() == "Keyboard"
        self.sim = S.Simulation(self._nouveau_correcteur(), periode=round(self.periode.var.get(), 2),
                                retard=round(self.retard.var.get(), 2), arret_leader=bool(self.arret.get()),
                                clavier=clavier, accel=self._accel(), bruit=self._bruit())
        self.t_reel = None
        self.lecture = True
        self.bouton_lecture.configure(text="Pause")
        self.ligne_cible.set_ydata([self.cible.var.get()] * 2)
        self.ax_d.set_xlim(0, FENETRE if clavier else S.duree_scenario())
        self.t_fenetre = 0.0
        self.stats = {"n": 0, "s": 0.0, "s2": 0.0, "min": math.inf, "max": 0.0, "hors": 0}
        self.stats_k = 0
        self.centre = None
        self.fond = None
        self._dessiner()

    def basculer_lecture(self) -> None:
        self.lecture = not self.lecture
        self.t_reel = None
        self.bouton_lecture.configure(text="Pause" if self.lecture else "Play")

    def _touche(self, e) -> None:
        cle = e.keysym if e.keysym in TOUCHES else e.keysym.lower()
        if cle not in TOUCHES:
            return
        (self.appuyees.add if e.type == tk.EventType.KeyPress else self.appuyees.discard)(cle)
        v = sum(TOUCHES[k][0] for k in self.appuyees)
        w = sum(TOUCHES[k][1] for k in self.appuyees)
        if self.sim is not None:
            self.sim.manette = (S.JOY_V * max(-1, min(1, v)), S.JOY_W * max(-1, min(1, w)))

    def sauver(self) -> None:
        SORTIE.mkdir(exist_ok=True)
        f = SORTIE / f"suivi_{time.strftime('%Y%m%d_%H%M%S')}.png"
        self.fig.savefig(f, facecolor=self.fig.get_facecolor(), dpi=130)
        self.lab_t.configure(text=f"saved {f.name}")

    def quitter(self) -> None:
        if self.anim_id is not None:
            try:
                self.after_cancel(self.anim_id)
            except tk.TclError:
                pass
            self.anim_id = None
        self.quit()

    # ------------------------------------------------------------------------------------------------ animation
    def _image_suivante(self) -> None:
        self.anim_id = None
        maintenant = time.perf_counter()
        sim = self.sim
        fin = sim.t >= S.duree_scenario() and not sim.clavier
        if self.lecture and not fin:
            if self.t_reel is not None:
                a_faire = min(maintenant - self.t_reel, 0.25) * VITESSES[self.vitesse.get()]
                for _ in range(int(round(a_faire / S.PAS))):
                    sim.pas()
                    if not sim.clavier and sim.t >= S.duree_scenario():
                        break
            self.t_reel = maintenant
        self._dessiner()
        self.anim_id = self.after(15, self._image_suivante)

    def _maj_stats(self) -> None:
        """Running statistics of the distance from t = 2 s, updated with the new samples only."""
        h = self.sim.h
        n = len(h["leader"])
        k = max(self.stats_k, int(2 / S.PAS))
        if n > k:
            L = np.array(h["leader"][k:n])[:, :2]
            Fs = np.array(h["suiveur"][k:n])[:, :2]
            d = np.hypot(*(L - Fs).T)
            st = self.stats
            st["n"] += len(d)
            st["s"] += d.sum()
            st["s2"] += (d * d).sum()
            st["min"] = min(st["min"], d.min())
            st["max"] = max(st["max"], d.max())
            st["hors"] += int(((d < S.D_MIN) | (d > S.D_MAX)).sum())
            self.stats_k = n

    def _dessiner(self) -> None:
        sim = self.sim
        L, F = sim.L, sim.F
        d = math.hypot(L[0] - F[0], L[1] - F[1])
        ax = self.ax
        complet = self.fond is None
        cx, cy = (L[0] + F[0]) / 2, (L[1] + F[1]) / 2
        if self.centre is None or abs(cx - self.centre[0]) > 0.4 * DEMI_VUE or \
                abs(cy - self.centre[1]) > 0.4 * DEMI_VUE:
            self.centre = (cx, cy)
            ax.set_xlim(cx - DEMI_VUE * 1.15, cx + DEMI_VUE * 1.15)
            ax.set_ylim(cy - DEMI_VUE, cy + DEMI_VUE)
            complet = True
        if sim.clavier and (sim.t > self.t_fenetre + FENETRE - 1.0 or sim.t < self.t_fenetre):
            self.t_fenetre = max(0.0, sim.t - FENETRE / 2)
            self.ax_d.set_xlim(self.t_fenetre, self.t_fenetre + FENETRE)
            complet = True

        n_trace = int(20 / S.PAS)
        hL = np.array(sim.h["leader"][-n_trace:] or [L])
        hF = np.array(sim.h["suiveur"][-n_trace:] or [F])
        self.trace_L.set_data(hL[:, 0], hL[:, 1])
        self.trace_F.set_data(hF[:, 0], hF[:, 1])
        for (disque, cap), etat in zip(self.robots, (L, F)):
            disque.center = etat[0], etat[1]
            cap.set_data([etat[0], etat[0] + 0.17 * math.cos(etat[2])],
                         [etat[1], etat[1] + 0.17 * math.sin(etat[2])])
        coul = CABLE_HORS if (d < S.D_MIN or d > S.D_MAX) else (
            CABLE_ALERTE if d > S.D_SECU or d < 0.6 else CABLE_OK)
        self.cable.set_data([L[0], F[0]], [L[1], F[1]])
        self.cable.set_color(coul)
        self.cable.set_linewidth(1.5 + 2.5 * min(1.0, max(0.0, (d - 1.0) / 0.5)))
        info = sim.info
        if "prediction" in info:
            p, c, lp = info["prediction"], info["cible"], info["leader"]
            self.pred.set_data(np.r_[F[0], p[:, 0]], np.r_[F[1], p[:, 1]])
            self.cible_pts.set_data(c[:, 0], c[:, 1])
            self.leader_pred.set_data(lp[:, 0], lp[:, 1])
        else:
            for a in (self.pred, self.cible_pts, self.leader_pred):
                a.set_data([], [])

        t0 = self.t_fenetre if sim.clavier else 0.0
        k0 = int(round(t0 / S.PAS))
        hl = np.array(sim.h["leader"][k0:] or [L])
        hf = np.array(sim.h["suiveur"][k0:] or [F])
        dd = np.hypot(hl[:, 0] - hf[:, 0], hl[:, 1] - hf[:, 1])
        t = t0 + np.arange(len(dd)) * S.PAS
        self.courbe_d.set_data(t, dd)
        u = np.array(sim.h["cmd_suiveur"][k0:] or [[0, 0]])
        self.courbe_v.set_data(t[:len(u)], u[:, 0])
        self.courbe_w.set_data(t[:len(u)], u[:, 1])

        etat = "   leader stopped" if sim.stop else ""
        texte = (f"t = {sim.t:5.1f} s{etat}\ndistance {d:.2f} m\n"
                 f"follower  v {sim.uF[0]:+.2f} m/s  ω {sim.uF[1]:+.2f} rad/s")
        tw = sim.info.get("twist_leader")
        if tw is not None and self.choix.get() in ("MPC fixed", "MPC real"):
            texte += (f"\nleader    v {sim.vL[0]:+.2f} m/s  ω {sim.vL[1]:+.2f} rad/s"
                      f"\nestimated v {tw[0]:+.2f} m/s  ω {tw[1]:+.2f} rad/s")
        self.txt_g.set_text(texte)
        self._maj_stats()
        st = self.stats
        if st["n"]:
            m = st["s"] / st["n"]
            et = math.sqrt(max(0.0, st["s2"] / st["n"] - m * m))
            lignes = [f"mean {m:.2f} m   std {et:.3f} m", f"min {st['min']:.2f} m   max {st['max']:.2f} m",
                      f"outside 0.5–1.5 m: {st['hors'] * S.PAS:.1f} s"]
        else:
            lignes = ["statistics from t = 2 s"]
        if sim.temps:
            lignes.append(f"MPC: {1e3 * np.mean(sim.temps[-50:]):.1f} ms per step, "
                          f"{int(np.sum(sim.echecs))} steps beyond the limits")
        self.txt_d.set_text(chr(10).join(lignes))
        fin = not sim.clavier and sim.t >= S.duree_scenario()
        self.lab_t.configure(text="end of the script" if fin else f"t = {sim.t:.1f} s")

        if complet:
            self.canvas.draw()                  # the draw event saves the background and draws the moving parts
        else:
            self.canvas.restore_region(self.fond)
            for a in self.animes:
                self.fig.draw_artist(a)
            self.canvas.blit(self.fig.bbox)


if __name__ == "__main__":
    Appli().mainloop()
