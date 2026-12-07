# Python version of the leader-follower project

A simulation of the two TurtleBots and of the P, PI and MPC followers of the project, without ROS. The equations,
settings and results are explained in the [main README](../README.md).

## Install

Python 3.10 or later.

```powershell
cd python
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

## Files

| File | Content |
|---|---|
| `suivi.py` | Unicycle robots, leader script, P, PI and MPC followers, step-by-step simulation, statistics |
| `observateur.py` | Observer of `poly_car.m` (observability, Ackermann's formula, estimation error), and the leader's speed observer and Kalman filter built the same way |
| `app_suivi.py` | Interface: run the script or drive the leader with the keyboard, and watch the follower |
| `robustesse.py` | Robustness study: the five followers on 200 random situations, results in `../docs/robustesse.csv` |
| `figures_rapport.py` | Regenerates the figures of the main README in `../docs/figures/` |
| `test_suivi.py` | Checks the controllers against the lab's code and the results of the README |
| `requirements.txt` | Python packages |

## Interface

```powershell
.\.venv\Scripts\python app_suivi.py
```

- **Follower**: P, PI, the lab's MPC, the fixed MPC, or the realistic MPC (the fixed one that knows the
  acceleration limit and estimates the leader's speed over 4 poses).
- **Leader**:
  - **Script** plays the 50 s run of the README, the same for every follower.
  - **Keyboard** lets you drive the leader with the arrow keys (or ZQSD / WASD), at up to 0.5 m/s and 90°/s,
    like the lab's joystick. In this mode, changing the follower keeps the robots where they are.
- **Leader stops above 1.4 m** turns on the safety rule of `joy_controller_mpc2.py`.
- **Robots**: limit the acceleration of both robots (m/s², and 3 times that in rad/s²), and add noise to the
  measured poses (cm on x and y, the same number ×0.01 rad on the yaw).
- **Computer**: the loop period (0.1 s in the lab) and a delay of the command, to see what a slow computer does.
- **Settings**: the target distance, the MPC horizon N, and how the fixed and realistic MPCs estimate the
  leader's speed (last 2 or 4 poses, observer with poles at 0.6, or Kalman). With these two MPCs, the view shows
  the leader's true speed next to the estimated one.
- **View**:
  - The floor seen from above. The cable is green within the limits, amber near them (below 0.6 m or above
    1.4 m), red outside (below 0.5 m or above 1.5 m).
  - For the MPC: the predicted path (dotted), its targets (×) and the predicted leader.
  - Top right: the statistics since t = 2 s.
- Bottom bar: **Pause** (or Space), the speed (×½ to ×4), and **Save figure**, which writes a PNG into
  `python/resultats/`.

## Using the model

```python
import suivi as S

r = S.simuler(S.CorrecteurMPC(S.MPC_TP), arret_leader=True)    # the lab's MPC, leader stops above 1.4 m
print(S.bilan(r))                                              # mean 1.08 m, min 0.29 m, max 1.41 m, ...

r = S.simuler(S.CorrecteurPI(), periode=0.3, retard=0.2)       # slow loop, delayed command
g = S.replace(S.MPC_CORRIGE, horizon=30, d_opt=0.9)            # another MPC setting
r = S.simuler(S.CorrecteurMPC(g), scenario=((20, 0.5, 0.0),))  # leader in a straight line

# less ideal robots: acceleration limited to 0.3 m/s², 2 cm and 0.02 rad of noise, noise draw number 4
r = S.simuler(S.CorrecteurMPC(S.MPC_REALISTE), accel=S.ACCEL_LISSEUR, bruit=S.BRUIT_LIDAR, graine=4)

# the fixed MPC with a Kalman filter for the leader's speed
r = S.simuler(S.CorrecteurMPC(S.replace(S.MPC_CORRIGE, estimateur="kalman")), bruit=S.BRUIT_LIDAR)

# the observer alone: estimated (v, omega) from each new pose (t, (x, y, theta))
import observateur as O
est = O.EstimateurLeader("place", pole=0.6)        # or O.EstimateurLeader("kalman")
v, w = est.mettre_a_jour(0.1, (0.05, 0.0, 0.0))
```

| Name | Content |
|---|---|
| `CorrecteurP`, `CorrecteurPI` | The lab's P and PI, gains as fields (`kp_d`, `ki_d`, `d_opt`, …) |
| `CorrecteurMPC(reglages)` | MPC; `MPC_TP` is the lab's version, `MPC_CORRIGE` the fixed one, `MPC_REALISTE` the fixed one for less ideal robots |
| `ReglagesMPC` | Horizon, commands per horizon, weights, bounds, output filter, each fix as a switch, the acceleration limit of the model (`accel`), and the leader's speed estimate (`estimateur`: `"poses"` with `fenetre_vitesse` poses, `"place"` with `pole_observateur`, or `"kalman"`) |
| `EstimateurPoses`, `observateur.EstimateurLeader` | The leader's speed estimators; `mettre_a_jour(t, pose)` returns `(v, ω)` |
| `simuler(...)` | Runs a scenario; returns `t`, `leader`, `suiveur`, `d`, the commands, the follower's real velocity and the MPC solve times. `accel` and `bruit` make the robots less ideal, `graine` picks the noise draw |
| `Simulation` | The same, one 10 ms step at a time (used by the interface) |
| `ACCEL_LISSEUR`, `BRUIT_LIDAR` | 0.3 m/s² and 0.9 rad/s²; 2 cm and 0.02 rad |
| `bilan(r)` | Mean, min, max and standard deviation of the distance, RMS error, time outside the limits, roughness of the speed command |
| `SCENARIO` | The leader script: `(duration s, v m/s, ω rad/s)` |

## Checks

```powershell
.\.venv\Scripts\python test_suivi.py       # or: pytest test_suivi.py
```

Twenty-four checks in about 50 s:

- the unicycle step against a fine integration, and the angle wrapping;
- the P and PI against the lab's code;
- the equivalent gain of the lab's MPC (0.603 s⁻¹, 1.63 m behind a 0.5 m/s leader) and its bounds on ω;
- its statistics against the report's;
- P, PI and the fixed MPC within the cable limits, and the lab's MPC outside them;
- the leader's stop and its hysteresis;
- the largest change of distance in one period;
- the MPC solve time;
- the observer of `poly_car.m`;
- the acceleration ramp, and its smooth version in the MPC;
- a new follower in keyboard mode starts from the speed the robot already has;
- the roughness of the command measured per control step, whatever the loop period;
- the leader's speed estimated over several poses;
- the noise: its standard deviation, and the same run for the same draw;
- with limited acceleration and noise, P and the fixed MPC outside the limits and the realistic MPC inside;
- the leader's observer: placed poles where asked, Kalman gain stable and slower for a noisier sensor;
- the observers exact on a straight line and on a rotation through 180°;
- Kalman in the MPC: as precise as the two-pose difference, with a much smoother command;
- the robustness draws: 30 s within the stick's limits, values in their ranges, the same seed giving the same
  situation; and the success rate's Wilson interval.

## Robustness study

```powershell
.\.venv\Scripts\python robustesse.py         # 200 draws on all cores but one, about 25 min
.\.venv\Scripts\python robustesse.py 20      # 20 draws, for a quick look
```

It writes `../docs/robustesse.csv` (one row per draw and follower: drawn values, success, closest and farthest
distance, spread, time outside the limits). The figures read that file, so they do not run the study again.

## Figures

```powershell
.\.venv\Scripts\python figures_rapport.py                  # all figures (about 10 min; the robustness figures read docs/robustesse.csv)
.\.venv\Scripts\python figures_rapport.py comparaison      # only some of them
.\.venv\Scripts\python figures_rapport.py capture_appli    # screenshot of the interface (needs a display)
```
