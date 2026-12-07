# Leader and follower joined by a cable: P, PI and MPC (SYSMER 3A project)

Two TurtleBots are joined by a 1.5 m cable. A person drives the leader with a joystick, and the follower must keep
its distance between 0.5 m (collision) and 1.5 m (the cable pulls). The project, written under ROS 1 with a
Qualisys motion capture, compared three followers: a proportional controller (P), a proportional-integral one (PI)
and a model predictive controller (MPC). The report (`CR_PROJET_Robot`, February 2025) found P and PI good, and
the MPC poor: it went as close as 0.18 m and as far as 1.53 m. The report blamed the leader's unpredictable
movements and a computer too slow for the MPC.

This repository adds a Python version that runs without ROS:

- a simulation of the two robots;
- the three controllers as written in the report's appendix;
- an MPC with its problems fixed;
- a test of the followers on less ideal robots: limited acceleration and noisy sensors;
- an observer and a Kalman filter for the leader's speed, built like the observer of `poly_car.m`;
- a robustness study over 200 random situations;
- the figures below, recomputed;
- an interface where you drive the leader yourself.

The main finding is that the MPC's poor results do not come from the computer. They come from how the problem
was set up. The MPC keeps one command over its whole 2 s horizon and aims at a point that does not move. Written
this way, it behaves like a slow proportional controller, with a gain of 0.60 s⁻¹. Behind a leader at 0.5 m/s it
settles 1.63 m away, which is beyond the cable.

![Interface](docs/figures/10_appli.png)

## 1. The robots and the simulation

Both robots are unicycles:

$$\dot x = v\cos\theta,\qquad \dot y = v\sin\theta,\qquad \dot\theta = \omega$$

Each robot is integrated exactly over each 10 ms step, as an arc of circle. The commands are cut to the limits of
the Kobuki base (0.7 m/s, 180°/s). The follower's controller runs every 0.1 s, as `rospy.Rate(10)` did in the lab.
It sees the poses the motion capture would give, with the yaw wrapped to [−180°, 180°).

The leader follows a 50 s joystick script, the same for every follower. The script covers the situations the
report describes:

- straight lines at full stick (0.5 m/s);
- curves and a slalom;
- stops;
- a half-turn on the spot that sends the leader back past the follower (its heading crosses 180° there);
- a tight turn.

The follower starts 1 m behind the leader.

![Leader script](docs/figures/01_scenario.png)

The lab's leader also had a safety rule (`joy_controller_mpc2.py`): it stops when the distance goes above 1.4 m,
and drives again below 1.1 m. Here it can be turned on or off.

## 2. The three controllers of the report

Let $d$ be the distance between the robots and $\beta$ the bearing of the leader seen from the follower. Then
$e = d - d_\text{opt}$ is the distance error and $e_\theta = \mathrm{wrap}(\beta - \theta)$ the bearing error.

| Controller | Law | Values in the code |
|---|---|---|
| P (`proportional_control.py`) | $v = K_d\,e$, $\omega = K_\theta\,e_\theta$ | $K_d = K_\theta = 10$, $\lvert v\rvert \le 10$, $d_\text{opt} = 1$ m |
| PI (`pi_control.py`) | $v = K_p e + K_i\!\int e$, $\omega = K_p e_\theta + K_i\!\int e_\theta$ | $K_p = 4$, $K_i = 1$, integrals within ±1, $\lvert v\rvert \le 1$, $\lvert\omega\rvert \le 2$ |
| MPC (`mpc_control_law.py`) | see below | $N = 20$, $Q = \mathrm{diag}(50, 50, 10)$, $R = 5\cdot10^{-6} I$, last step × 10 |

The MPC minimises, over a command $u = (v, \omega)$:

$$J(u) = \sum_{k=1}^{N} w_k\,(x_k - x_\text{ref})^\top Q\,(x_k - x_\text{ref}) + \sum_k u_k^\top R\,u_k,
\qquad w_N = 10$$

The reference is a point $d_\text{opt} = 0.8$ m behind the leader, with the leader's heading:

$$x_\text{ref} = \big(x_L - d_\text{opt}\cos\theta_L,\; y_L - d_\text{opt}\sin\theta_L,\; \theta_L\big)$$

The predicted states $x_k$ come from the unicycle model (Euler, Δt = 0.1 s). The code adds three constraints on
the predicted distance $d_1$ after one step: $0.5 \le d_1 \le 1.5$ and $d_1 \le 1.4$. It switches them off below
0.6 m. The command is bounded by `Bounds(lb=[-1, -2], ub=[1, 1])`, then smoothed:
$u \leftarrow 0.5\,u + 0.5\,u_\text{prev}$.

The lab solved this with `scipy.optimize` through a package of the supervisor (`pympc`). Here the same problem is
solved in NumPy:

- the constraints become a heavy quadratic penalty;
- a grid of commands gives the starting point;
- Levenberg–Marquardt finishes.

One step takes 5 to 15 ms on average on a laptop, and at most about 50 ms, so the 0.1 s loop always has time.

## 3. Why the lab's MPC trails the leader

Three settings, taken together, change what this MPC does:

- `time_steps_per_actuation = 20` with `horizon = 20`: a single command is held for the whole 2 s.
- `compute_objective()` gives one target, which `set_target()` copies to every step of the horizon. The MPC
  therefore does not predict the leader: it aims at where the target is now.
- The constraints apply to the next step only, and against the leader's current position.

Take a leader driving straight ahead and a target $e$ metres in front of the follower. With a held speed $v$, the
cost on $x$ is $\sum_k w_k (e - v\,t_k)^2$ with $t_k = k\,\Delta t$. Its minimum is

$$v^\ast = \frac{\sum_k w_k t_k}{\sum_k w_k t_k^2}\; e = k\,e,\qquad k = 0.603\ \text{s}^{-1}
\quad (N = 20,\ \Delta t = 0.1\ \text{s},\ w_N = 10)$$

The MPC is then a proportional controller with a gain of 0.60 s⁻¹, where the P of the lab has 10 s⁻¹. To follow a
leader at $V$ = 0.5 m/s it needs an error $e = V/k$ = 0.83 m, so it settles at

$$d = d_\text{opt} + V/k = 0.8 + 0.83 = 1.63\ \text{m}$$

The simulation gives 1.629 m.

- **The 0.8 m target was a workaround.** It is the report's own fix (§5.5.4: "the follower was always late").
  It could not be enough.
- **The constraint then has no solution.** As soon as the distance goes above 1.4 m, no command brings it back
  below 1.4 m in one step of 0.1 s: the follower gains at most 0.7 × 0.1 = 0.07 m per step on a leader that drives
  away. Over the script, 96 steps have no feasible command.
- **A longer horizon makes it worse.** A longer horizon only makes the single command smaller.

![Lag of the lab's MPC](docs/figures/02_retard_mpc.png)

Two smaller problems add to this:

- The bounds are not symmetric: the code allows ω between −2 and +1 rad/s, while the report gives ±2. The
  follower can turn right twice as fast as left.
- The heading error $\theta - \theta_L$ is not wrapped. When the leader's heading crosses ±180°, the target heading
  jumps by 360° and the follower turns the long way round. This is an assumption: it depends on how `pympc`
  computes the error, and its source is not in the repository.

## 4. The four followers on the same script

The fixed MPC is described in §6. Without the leader's stop:

| Follower | Target (m) | Mean (m) | Min (m) | Max (m) | Std (m) | Out of [0.5, 1.5] | Follower drives |
|---|---|---|---|---|---|---|---|
| P | 1.0 | 1.015 | 0.952 | 1.050 | 0.030 | 0 s | 13.5 m |
| PI | 1.0 | 0.999 | 0.863 | 1.116 | 0.062 | 0 s | 14.5 m |
| MPC (lab) | 0.8 | 1.176 | **0.003** | **1.566** | 0.312 | 6.6 s | 16.8 m |
| MPC (fixed) | 1.0 | 0.992 | 0.888 | 1.068 | **0.023** | 0 s | 14.4 m |

The leader drives 16.9 m.

![Distance over time](docs/figures/03_comparaison.png)

The lab's MPC behaves as the analysis of §3 predicts:

- On straight lines it drifts beyond 1.5 m.
- When the leader stops or turns back, it drives into it: at 40 s the distance falls to 3 mm.
- Its path also shows the long-way turn at the half-turn (bottom left of the next figure).

![Paths](docs/figures/04_trajectoires.png)

## 5. Against the lab's measurements

The report ran the MPC with the leader's stop above 1.4 m, then replayed the leader's recorded path for P and PI.
In the simulation, P and PI never reach 1.4 m, so the stop does not change their run.

| Follower | | Mean (m) | Min (m) | Max (m) | Std (m) |
|---|---|---|---|---|---|
| P | lab | 1.065 | 0.922 | 1.122 | 0.052 |
| | simulation | 1.015 | 0.952 | 1.050 | 0.030 |
| PI | lab | 1.067 | 0.921 | 1.123 | 0.053 |
| | simulation | 0.999 | 0.863 | 1.116 | 0.062 |
| MPC | lab | 1.089 | 0.184 | 1.530 | 0.280 |
| | simulation | 1.081 | 0.289 | 1.411 | 0.272 |

![Simulation against the report](docs/figures/05_tableau.png)

The leader's recorded path is not available, so the script cannot be the same run. Still, the simulation
reproduces the lab's MPC closely:

- mean 1.08 m against 1.09 m;
- standard deviation 0.27 m against 0.28 m;
- a minimum well under 0.5 m.

The leader had to stop 7 times (7.5 s in all). With P and PI, the lab's distances are a little longer than the
simulated ones, probably because the real leader was not driven exactly at 0.5 m/s.

## 6. Fixing the MPC, one change at a time

The fixed MPC minimises

$$J = \sum_{k=1}^{N} w_k\Big[q\,\lVert p_k - p_{\text{ref},k}\rVert^2 + q\,\mathrm{wrap}(\theta_k - \theta_{L,k})^2
+ w_d\,(d_k - d_\text{opt})^2\Big] + r\sum_k \lVert u_k\rVert^2 + r_\Delta \sum_k \lVert \Delta u_k \rVert^2
+ \rho \sum_k \big[\max(0,\ 0.6 - d_k)^2 + \max(0,\ d_k - 1.3)^2\big]$$

Each term is a change from the lab's version:

- **Predicted leader.** The leader is moved forward at its own speed, estimated from its last two poses. The
  target $p_{\text{ref},k}$ and the distance $d_k$ use that prediction.
- **Limits over the whole horizon.** The distance limits apply at every step of the horizon, with a 0.1 m margin.
- **Four commands.** The horizon carries 4 commands (one every 0.5 s), with no output filter.
- **Bug fixes.** The heading error is wrapped and the bounds are symmetric (±0.7 m/s, ±180°/s).
- **Distance term.** A term on the distance error is added, the target goes back to 1 m, and the weight on the
  point behind the leader is small: $q = 0.3$, $w_d = 50$, $r = 1$, $r_\Delta = 2$.

![Ablation](docs/figures/06_ablation.png)

| Step | Out of limits | RMS error |
|---|---|---|
| lab | 6.6 s | 0.488 m |
| + wrapped heading, symmetric bounds | 6.1 s | 0.480 m |
| + predicted leader | 15.3 s (too close) | 0.270 m |
| + limits on the whole horizon | 0 | 0.129 m |
| + 4 commands, no output filter | 0.4 s | 0.108 m |
| + distance term, target 1 m | 0 | 0.025 m |

The step that matters is the prediction of the leader: it removes the lag of §3. On its own it overshoots and comes
too close, because the limits still apply to the next step only. The limits over the horizon fix that. The fixed
MPC ends with the smallest spread of the four followers (0.023 m), and drives about as far as P and PI.

## 7. Was the computer to blame?

The report explains the MPC's failures by the computer's slowness, and quotes a jump from 1.34 m to 1.54 m in one
iteration. Two checks:

- **That jump needs a slow loop.** Both robots driving apart at full speed change the distance by at most
  0.5 + 0.7 = 1.2 m/s, that is 0.12 m per 0.1 s period. A 0.2 m jump needs at least 0.17 s between two samples,
  so the jump does show a loop running late. With the loop on time, no simulated follower jumps more than 0.10 m
  in one period.
- **A slow loop is not what makes the MPC fail.** A slow loop makes the lab's MPC worse, but it is outside the
  limits for 6.6 s even at the nominal 0.1 s. P, PI and the fixed MPC stay inside the limits with a 0.5 s loop
  period. Delay hurts the P first: it leaves the limits for 0.2 s with 0.4 s of delay and for 13.7 s with 0.5 s.
  The PI leaves them for 0.3 s at 0.5 s of delay, and the fixed MPC not at all.

![Loop period and delay](docs/figures/07_lenteur.png)

So the computer adds to the problem, but the setup of §3 is what drives the lab's MPC outside the limits.

## 8. Staying behind the leader costs travel

The lab's MPC aims at a point behind the leader. When the leader turns back, that point swings around it, and the
follower must drive around to reach it. The weight $q$ on that point sets the compromise:

- **$q$ large**: the follower stays behind the leader but drives up to 19 m.
- **$q$ small**: it keeps its distance more tightly, and drives as far as the P (14 m).

![Weight on the point behind](docs/figures/08_poids.png)

## 9. Observer of `poly_car.m`

`poly_car.m` is a separate exercise: an observer for a third-order discrete model with output $y = x_1$:

$$A_d = \begin{pmatrix}0.5 & 1 & 0\\ -1 & 0 & 1\\ 0.25 & 0 & 0\end{pmatrix},\quad
B_d = \begin{pmatrix}0.58\\ -1.06\\ 0.45\end{pmatrix},\quad C = (1\ 0\ 0)$$

- **The model.** Its characteristic polynomial is $z^3 - 0.5z^2 + z - 0.25$, with eigenvalues
  $0.117 \pm 0.961j$ and $0.267$. It is stable, but lightly damped ($|z|$ = 0.968), and observable (rank 3).
- **The gain.** `acker(Ad', C', [0.1 0.1 0.1])'` places the three poles of $A_d - KC$ at 0.1, which gives
  $K = (0.2,\ -0.97,\ 0.249)^\top$. As $A_d$ is in observable canonical form, $K$ is the difference between the
  desired and the actual coefficients: (−0.3 + 0.5, 0.03 − 1, −0.001 + 0.25).
- **The result.** The estimation error is under 1 % after 5 steps. A copy of the model without correction would
  still oscillate after 30 steps.

![Observer](docs/figures/09_observateur.png)

§12 uses the same method on the project itself, to estimate the leader's speed.

## 10. The repository against the report

- **`mpc.py`.** It calls `MPCController`, `set_target(target)`, `add_constraint("distance", ...)` and
  `compute_optimal_control()`. The controller in the report's appendix (`mpc_control_law.py`) uses `MPC` and
  `Model` from the same package, with a different interface. `mpc.py` looks like an early draft. The Python
  version follows the appendix.
- **`schema_mpc_control`.** It describes a sampling MPC: candidate actions $(v, \omega)$, each simulated over $N$
  steps. With a single command held over the horizon, the appendix's MPC does choose one constant $(v, \omega)$,
  so the diagram matches it. The Python version starts from such a grid too.
- **Bounds on ω.** The report gives −2 ≤ ω ≤ 2; the code has `Bounds(lb=[-1, -2], ub=[1, 1])`.
- **Solver.** The report speaks of quadratic solvers. The problem is not quadratic (the unicycle model is
  nonlinear) and is solved by `scipy.optimize` with constraints.
- **Table 8.** It swaps the P and PI rows relative to Table 7 and the text. Section 5 uses the text: P 1.065 m,
  PI 1.067 m.

## 11. Less ideal robots: limited acceleration and noisy sensors

Everything above assumes perfect robots: a new speed is reached at once, and the poses are exact (the lab's
motion capture is close to that). Two effects are added here, both switchable in the simulation and in the
interface.

- **Acceleration limit.** Each robot moves its velocity towards the command at no more than $a$ (m/s²) and $3a$
  (rad/s²):

  $$v_{k+1} = v_k + \operatorname{clip}\left(u_k - v_k,\ -a\,\Delta t,\ a\,\Delta t\right)$$
ight)$$

  A Kobuki's real limit depends on the velocity smoother it runs and was not measured in the lab, so $a$ is swept
  from 0.15 to 1 m/s². The detailed runs use 0.3 m/s² (0.9 rad/s²), a cautious smoother.
- **Sensor noise.** White noise is added to the measured $x$, $y$ and yaw, with a standard deviation of 2 cm and
  0.02 rad (about 1°). That is the order of a lidar or of odometry, not of a motion capture.

One more follower is tested, the **realistic MPC**. It is the fixed MPC with two changes:

- **It knows the acceleration limit.** Its prediction model includes the limit, with a tanh in place of the clip:
  $v_{k+1} = v_k + a\Delta t\,\tanh\big((u_k - v_k)/(a\Delta t)\big)$. With the clip, the cost is flat for every
  command beyond what the robot can reach in one step. The solver then sees no slope and stops early: in a first
  version, knowing the limit made the MPC *worse* in the tight turn. The tanh differs from the clip by less than
  8 mm/s and keeps a slope.
- **It estimates the leader's speed over 4 poses** (0.3 s), as the least-squares slopes of $x$, $y$ and the
  unwrapped heading against time, instead of the difference of the last two poses.

**Acceleration alone.** Above 0.4 m/s² the limit changes little. Below that, the fixed MPC fails first: its model
believes the follower can stop or turn at once, so its plans are wrong. At 0.3 m/s² it is outside the limits for
3.5 s. The realistic MPC, told the limit, stays inside down to 0.15 m/s². P and PI hold up to 0.3 m/s² and fail
below. Above 0.4 m/s² the realistic MPC is a little less precise than the fixed one: its 4-pose estimate of the
leader lags.

![Acceleration limit](docs/figures/11_acceleration.png)

**Noise alone.** Nobody leaves the limits at 2 cm, but the commands get rough. The P multiplies the noise on the
distance by its gain of 10: its speed command changes by 5 m/s² from one period to the next, against 0.4 m/s²
without noise. The fixed MPC differentiates the leader's poses, which amplifies the noise as well. The 4-pose
estimate halves that roughness, at the cost of a little lag (std of the distance 0.030 m instead of 0.028 m at
2 cm).

![Sensor noise](docs/figures/12_bruit.png)

**Both together.** Here the picture changes. The table gives the mean over 5 noise draws (worst draw in brackets):

| Follower | Std of the distance | Range over the 5 draws | Out of [0.5, 1.5] | Roughness of $v$ |
|---|---|---|---|---|
| P | 0.517 m | 0.00 to 2.79 m | 11.3 s (20.1 s) | 2.3 m/s² |
| PI | 0.541 m | 0.20 to 4.08 m | 11.2 s (26.9 s) | 1.3 m/s² |
| MPC (fixed) | 0.229 m | 0.50 to 2.21 m | 3.0 s (6.1 s) | 1.8 m/s² |
| MPC (realistic) | **0.094 m** | **0.60 to 1.33 m** | **0 s (0 s)** | 1.1 m/s² |

![Both effects](docs/figures/13_realisme.png)

Each effect alone is harmless for the P and the PI, but together they make them fail. Their noisy commands use up
the small acceleration budget: the robot spends it following the noise, so when the leader turns back on the
spot (t ≈ 20 s), the follower cannot turn in time and the distance runs away. The realistic MPC plans with the
limit and gets a smoother estimate of the leader, so it is the only follower that stays inside the limits.

The price is a model that must match the robot. On the ideal robots, the realistic MPC believes in limits that
are not there. It is then the least precise of the four (std 0.074 m against 0.023 m for the fixed MPC), though
still inside the limits. It also takes about twice as long per step as the fixed MPC (about 20 ms), which still
fits in the 100 ms period. On a real Kobuki, the limit would have to be measured, for example from a speed step
logged on the `odom` topic.

Its velocity at the start of each prediction is not measured: it is the last command, ramped at the
acceleration limit. Feeding it the measured velocity (the `odom` twist) instead was tried. It helps on ideal
robots (std 0.050 m instead of 0.074 m), but hurts when the command is delayed. With a delay, the believed
velocity runs ahead of the real one, which is roughly the velocity the robot will have when the new command
lands, so it partly makes up for the delay. With 0.3 m/s², no noise and 0.4 s of delay, the realistic MPC is
outside the limits for 0.7 s with the believed velocity and 2.8 s with the measured one. Neither version models
the delay itself: with 0.2 s of delay it stays inside the limits, but 20 of its steps cannot meet them.

## 12. An observer for the leader's speed

The fixed MPC predicts the leader, so it needs the leader's speed $(v, \omega)$, which nobody measures. So far it
came from the last poses: the difference of the last two (the lab's code), or a least-squares fit over four
(§11). Both are then smoothed half and half with the previous estimate. This section replaces them with an
observer built like the one of `poly_car.m` (§9).

**The model.** Each coordinate of the leader, $x$, $y$ and its heading, is assumed to move at constant speed
between two samples. Only the position is measured:

$$s_{k+1} = A\,s_k,\qquad A = \begin{pmatrix}1 & \Delta t\\ 0 & 1\end{pmatrix},\qquad
s = \begin{pmatrix}\text{position}\\ \text{speed}\end{pmatrix},\qquad y_k = C\,s_k,\quad C = (1\ \ 0)$$

**The observer.** It predicts, then corrects with the new measurement:

$$s^-_k = A\,\hat s_{k-1},\qquad \hat s_k = s^-_k + L\,(y_k - C\,s^-_k)$$

The estimation error then follows $e_k = (A - LCA)\,e_{k-1}$. Its two poles are placed with the same `acker` as
`poly_car.m`, applied to the pair $(A, CA)$. For the heading, the correction $y_k - Cs^-_k$ is wrapped to
±180°, so a heading that crosses 180° does no harm. The leader's speed is then
$v = \dot x\cos\theta + \dot y\sin\theta$ and $\omega = \dot\theta$.

**The choice of the poles** is a compromise:
- **Poles near 0** correct hard and follow the leader at once, but pass the noise through. At 0 the observer is a
  finite difference.
- **Poles near 1** filter the noise but lag behind every change of speed.

**The Kalman filter** has the same form. It computes $L$ from the noise levels instead of from chosen poles: the
measurement noise (2 cm, 0.02 rad) and how fast the leader can change its speed (white accelerations of
0.5 m/s² on $x$ and $y$, 1.5 rad/s² on the heading). Its gain puts the poles at $0.66 \pm 0.25j$ for $x$ and $y$,
and at $0.44 \pm 0.32j$ for the heading.

![Leader's speed observer](docs/figures/14_observateur_leader.png)

**On the leader alone** (top of the figure: the leader on its script, its poses measured every 0.1 s, mean over
5 noise draws):
- **Without noise,** the faster the poles, the better.
- **With noise,** the error has a minimum: near 0.6 for $v$, but near 0.4 for $\omega$. A single pole for all
  three coordinates cannot be best for both.
- **Kalman** picks a different speed for each coordinate, so it has the smallest error with noise on both:
  0.051 m/s and 0.110 rad/s, against 0.116 m/s and 0.132 rad/s for the difference of two poses. Tuned for 2 cm of
  noise, it is slower than needed when there is none.

**In the loop** (fixed MPC; the last column is the realistic MPC of §11, limited acceleration and noise; mean over
5 noise draws):

| Leader's speed from | Error on $v$, $\omega$ (noise) | Std, ideal robots | Std, noise | Roughness of $v$, noise | Std, both (realistic MPC) |
|---|---|---|---|---|---|
| last 2 poses | 0.116 m/s, 0.132 rad/s | **0.023 m** | **0.029 m** | 2.17 m/s² | 0.100 m |
| last 4 poses | 0.059 m/s, 0.123 rad/s | 0.027 m | 0.031 m | **1.14 m/s²** | 0.094 m |
| observer, poles at 0.6 | 0.054 m/s, 0.151 rad/s | 0.031 m | 0.035 m | 1.18 m/s² | 0.100 m |
| Kalman | **0.051 m/s, 0.110 rad/s** | 0.025 m | **0.029 m** | 1.18 m/s² | **0.090 m** |

- **Kalman is the only estimate that gets both advantages.** It is as precise as the two-pose difference (std
  0.029 m with noise) and nearly as smooth as the four-pose fit (1.18 m/s² against 2.17 m/s²).
- **The gains in distance are small.** The MPC weighs the leader's speed lightly: it mostly re-plans every 0.1 s
  from the measured poses. A better estimate shows mainly in a smoother command.
- **The realistic MPC keeps its four-pose fit.** With Kalman it would gain 4 mm of spread, which does not justify
  changing the figures of §11. The interface offers all four estimates, and shows the leader's true speed next to
  the estimated one.

## 13. Robustness: 200 random situations

All the results above come from one leader path, the 50 s script. To check that they do not depend on it, each
follower is run on 200 random situations. Each situation draws:

- **a 30 s leader path:** 1 s at rest, then segments at random until 30 s. Each segment is a straight line
  (35 %), a curve (35 %), a stop (15 %) or a half-turn on the spot at full stick (15 %). Durations are 1 to 4 s,
  speeds 0.2 to 0.5 m/s, turn rates 0.3 to 1.2 rad/s;
- **an acceleration limit**, uniform between 0.15 and 1 m/s² (and 3 times that in rad/s²);
- **a sensor noise**, uniform between 0 and 4 cm (and the same number ×0.01 rad);
- **a command delay**, uniform between 0 and 0.3 s.

The five followers play the same 200 situations. The realistic MPC is told each situation's acceleration limit.
A draw **succeeds** when the distance stays within [0.5 m, 1.5 m] after the first 2 s. The results are in
`docs/robustesse.csv`, one row per draw and follower.

| Follower | Success | 95 % interval | Closest, worst draw | Farthest, worst draw | Median std | Mean time out |
|---|---|---|---|---|---|---|
| P | 12.5 % | 9 to 18 % | 0.02 m | 11.0 m | 0.93 m | 13.1 s |
| PI | 43 % | 36 to 50 % | 0.00 m | 8.5 m | 0.25 m | 5.7 s |
| MPC (lab) | 5 % | 3 to 9 % | 0.00 m | 3.8 m | 0.34 m | 4.9 s |
| MPC (fixed) | 72 % | 65 to 78 % | 0.01 m | 2.5 m | 0.089 m | 0.97 s |
| MPC (realistic) | **93 %** | **89 to 96 %** | **0.22 m** | 2.8 m | **0.075 m** | **0.14 s** |

The interval is Wilson's, for 200 draws. The ranking of §4 and §11 holds, and the gaps between the followers are
far larger than the intervals.

![Success rate by drawn quantity](docs/figures/15_robustesse.png)

![Closest and farthest distances](docs/figures/16_robustesse_extremes.png)

**What makes each follower fail** (figure 15, success rate in each quarter of the range of each drawn quantity):

- **P: the delay.** It succeeds in 51 % of the draws with less than 0.08 s of delay, and in none from 0.1 s on.
  On a stopped leader the P is a delayed integrator: $\dot e = -K_d\,e(t-\tau)$, which oscillates without end as
  soon as $K_d\,\tau > \pi/2$. With $K_d = 10\ \text{s}^{-1}$ that is $\tau > 0.16$ s. Sampling at 0.1 s adds about
  half a period, so the limit falls near 0.1 s, as observed. On ideal robots the saturation at 0.7 m/s keeps that
  oscillation small (0.12 m peak to peak at 0.1 s), which is why §7 found the P inside the limits with up to
  0.3 s of delay. With an acceleration limit of 1 m/s² the same oscillation reaches 0.56 m, and the P leaves the
  cable.
- **PI: the delay and the acceleration limit.** Its lower gains stand the delay better, but it wins none of the
  draws below 0.36 m/s².
- **Fixed MPC: the acceleration limit,** as in §11. Its model believes in instant speed changes: it succeeds in
  30 % of the draws below 0.36 m/s² and in all of them above 0.79 m/s². High noise also hurts it.
- **Realistic MPC: the delay, which it does not model** (§11). Each of its 14 failures has at least 0.13 s of
  delay, most of them with a low acceleration limit or strong noise as well.
- **Lab MPC:** it fails nearly everywhere, whatever the conditions, as §3 predicts.

**Limits of the study.** The ranges are guesses for a Kobuki with a lidar or odometry, not measurements. Robots
that are better on one axis (a faster smoother, a motion capture) would move every follower to the right of
figure 15. The leader is random, not a person reacting to the follower. The solve times measured in this study
are not meaningful: seven simulations shared the processor.

## 14. Limits

- The cable is not modelled: neither its tension nor its drag. The report did not model it either, nor attach it
  in the experiments.
- **Simple robot and sensor models.** §11 adds an acceleration limit and white noise, with values that are
  plausible but not measured. There is no wheel slip, no motor dynamics beyond the limit, and no noise
  correlated in time, such as odometry drift.
- **Scripted leader.** The leader follows a script, not a person. A person reacts to the follower, and the
  report's leader did not move exactly like this.
- **Assumed MPC details.** The cost of `pympc` is reconstructed from the parameters in the appendix: the exact
  weights per step and the handling of the heading are assumptions. The analysis of §3 does not depend on them:
  it only needs one held command and a fixed target.

## 15. Repository

```
python/
  suivi.py             robots, P, PI and MPC followers, simulation, statistics
  observateur.py       observer of poly_car.m (Ackermann's formula), observer and Kalman filter of the leader
  app_suivi.py         interface: run the script or drive the leader with the keyboard
  robustesse.py        robustness study: 200 random situations
  figures_rapport.py   figures of this README
  test_suivi.py        24 checks
mpc.py                 MPC draft of the project (ROS 1)
poly_car.m             observer exercise (MATLAB)
schema_mpc_control     diagram of the MPC loop (Graphviz)
docs/figures/          figures of this README
docs/robustesse.csv     results of the robustness study
```

```powershell
cd python
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python app_suivi.py
```

Details on the Python files in [python/README.md](python/README.md).
