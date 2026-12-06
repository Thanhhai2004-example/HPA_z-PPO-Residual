"""Quadrotor attitude environment (Section 2, Eq. 1) with PID baseline (Section 3.1).

Everything that the paper specifies is taken verbatim:
  * dynamics Eq.(1), parameters Table 3
  * disturbances d1=-0.5 sin(15t), d2=0.5 cos(10t), d3=1.5 sin(5t)      (Sec. 4.3)
  * references phi_d=pi/18 sin(1.2 pi t), theta_d=pi/18 sin(1.2 pi t+pi/3),
               psi_d=pi/12 sin(0.8 pi t+pi/6)                             (Sec. 4.3)
  * PID gains Kp=[200,200,150], Ki=[0.8,1.0,1.2], Kd=[5,6,5]              (Sec. 4.3)
  * 20 s episodes, 4000 steps  -> dt = 0.005 s                            (Sec. 4.1)
  * observation o_t in R^15 (Eq. 24), preview p_t in R^6 (Eq. 26)
  * action = residual torque in [-1,1]^3 scaled to physical units (Eq. 27)
  * reward Eq. (28)

Things the paper does NOT specify are collected in EnvConfig and documented
in README (section "Gia dinh").
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class EnvConfig:
    # --- given by the paper ---
    Ix: float = 0.5
    Iy: float = 0.5
    Iz: float = 0.7
    kf: tuple = (0.3, 0.3, 0.3)
    dt: float = 0.005
    max_steps: int = 4000
    Kp: tuple = (200.0, 200.0, 150.0)
    Ki: tuple = (0.8, 1.0, 1.2)
    Kd: tuple = (5.0, 6.0, 5.0)
    H: int = 64            # history length
    P: int = 128           # preview length
    # --- NOT given by the paper (assumptions, tunable) ---
    action_scale: tuple = (5.0, 5.0, 5.0)   # N*m  residual torque bound
    kappa: float = 100.0    # weight of sum |e|   (e in rad)
    chi: float = 0.001      # weight of sum u^2
    varpi: float = 0.1      # weight of sum (u_t - u_{t-1})^2
    penalize_total_u: bool = True   # True (paper Eq. 28): u = u_pid + du in reward; False: only residual du
    init_angle_std_deg: float = 5.0
    init_rate_std: float = 0.2      # rad/s
    max_angle_deg: float = 60.0     # early termination thresholds
    max_rate: float = 15.0          # rad/s
    term_penalty: float = 200.0
    disturbance: bool = True
    random_dist_phase: bool = False
    random_reference: bool = False  # randomize amplitude/frequency/phase during training
    rk4: bool = True
    normalize_obs: bool = True   # du -> du/scale, du_dot -> du_dot*dt/scale  (paper: raw; raw |du_dot| ~ 150 on average swamps learning)
    pid_d_on_measurement: bool = True  # D term uses -eta_dot (no reference-rate feedforward)


def paper_reference(t):
    """Reference of Sec. 4.3; returns (eta_d, eta_d_dot) arrays of shape (..., 3)."""
    t = np.asarray(t, dtype=np.float64)
    A = np.array([np.pi / 18, np.pi / 18, np.pi / 12])
    w = np.array([1.2 * np.pi, 1.2 * np.pi, 0.8 * np.pi])
    ph = np.array([0.0, np.pi / 3, np.pi / 6])
    arg = t[..., None] * w + ph
    return A * np.sin(arg), A * w * np.cos(arg)


class Reference:
    def __init__(self, A, w, ph):
        self.A, self.w, self.ph = map(np.asarray, (A, w, ph))

    @classmethod
    def paper(cls):
        return cls([np.pi / 18, np.pi / 18, np.pi / 12],
                   [1.2 * np.pi, 1.2 * np.pi, 0.8 * np.pi],
                   [0.0, np.pi / 3, np.pi / 6])

    @classmethod
    def random(cls, rng):
        A = rng.uniform(0.5, 1.2, 3) * np.array([np.pi / 18, np.pi / 18, np.pi / 12])
        w = rng.uniform(0.6, 1.2, 3) * np.array([1.2 * np.pi, 1.2 * np.pi, 0.8 * np.pi])
        ph = rng.uniform(0, 2 * np.pi, 3)
        return cls(A, w, ph)

    def __call__(self, t):
        t = np.asarray(t, dtype=np.float64)
        arg = t[..., None] * self.w + self.ph
        return self.A * np.sin(arg), self.A * self.w * np.cos(arg)


class PID:
    """u_pid = Kp e + Ki int e dt + Kd * (-eta_dot) by default (pid_d_on_measurement); Kd e_dot as in Eq. 4 otherwise."""

    def __init__(self, cfg: EnvConfig):
        self.Kp, self.Ki, self.Kd = (np.array(x) for x in (cfg.Kp, cfg.Ki, cfg.Kd))
        self.dt = cfg.dt
        self.d_on_meas = cfg.pid_d_on_measurement
        self.reset()

    def reset(self):
        self.ie = np.zeros(3)

    def __call__(self, e, edot, rate=None):
        self.ie += e * self.dt
        d = -rate if (self.d_on_meas and rate is not None) else edot
        return self.Kp * e + self.Ki * self.ie + self.Kd * d


class QuadAttitudeEnv:
    """Residual-RL attitude environment.

    State x = [phi, theta, psi, p, q, r] (Euler angles + Euler-angle rates, as in Eq. 1).
    reset() / step() return the *instantaneous* observation o_t (15,) and the
    preview block (P, 6) for t+1..t+P. The history window is assembled by the
    agent-side buffer (see hpa.ppo.SeqBuilder) so that the env stays cheap.
    """

    obs_dim = 15
    prev_dim = 6
    act_dim = 3

    def __init__(self, cfg: EnvConfig | None = None, seed: int | None = None):
        self.cfg = cfg or EnvConfig()
        c = self.cfg
        self.I = np.array([c.Ix, c.Iy, c.Iz])
        self.kf = np.array(c.kf)
        self.scale = np.array(c.action_scale)
        self.pid = PID(c)
        self.rng = np.random.default_rng(seed)
        self.ref = Reference.paper()
        self.dist_phase = np.zeros(3)

    # ------------------------------------------------------------------ dynamics
    def disturbance(self, t):
        if not self.cfg.disturbance:
            return np.zeros(3)
        ph = self.dist_phase
        return np.array([-0.5 * np.sin(15 * t + ph[0]),
                         0.5 * np.cos(10 * t + ph[1]),
                         1.5 * np.sin(5 * t + ph[2])])

    def f(self, x, u, t):
        phi_d, th_d, psi_d = x[3:]
        Ix, Iy, Iz = self.I
        k1, k2, k3 = self.kf
        d = self.disturbance(t)
        acc = np.array([
            -k1 / Ix * phi_d - (Iz - Iy) / Ix * th_d * psi_d + u[0] / Ix + d[0],
            -k2 / Iy * th_d - (Ix - Iz) / Iy * phi_d * psi_d + u[1] / Iy + d[1],
            -k3 / Iz * psi_d - (Iy - Ix) / Iz * phi_d * th_d + u[2] / Iz + d[2],
        ])
        return np.concatenate([x[3:], acc])

    def integrate(self, x, u, t):
        h = self.cfg.dt
        if not self.cfg.rk4:
            return x + h * self.f(x, u, t)
        k1 = self.f(x, u, t)
        k2 = self.f(x + 0.5 * h * k1, u, t + 0.5 * h)
        k3 = self.f(x + 0.5 * h * k2, u, t + 0.5 * h)
        k4 = self.f(x + h * k3, u, t + h)
        return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    # ------------------------------------------------------------------ helpers
    def _errors(self):
        eta_d, etad_d = self.ref(self.t)
        e = eta_d - self.x[:3]
        edot = etad_d - self.x[3:]
        return e, edot

    def _obs(self):
        e, edot = self._errors()
        du, dud = self.du_prev, self.du_dot_prev
        if self.cfg.normalize_obs:
            du, dud = du / self.scale, dud * self.cfg.dt / self.scale
        return np.concatenate([e, edot, self.x[:3], du, dud]).astype(np.float32)

    def preview(self):
        """p_{t+1..t+P}  (P, 6)."""
        ts = self.t + self.cfg.dt * np.arange(1, self.cfg.P + 1)
        a, b = self.ref(ts)
        return np.concatenate([a, b], axis=-1).astype(np.float32)

    def full_preview_table(self, n_steps):
        """Precompute p_k for k = 0..n_steps+P (used to speed up rollouts)."""
        ts = self.cfg.dt * np.arange(0, n_steps + self.cfg.P + 2)
        a, b = self.ref(ts)
        return np.concatenate([a, b], axis=-1).astype(np.float32)

    # ------------------------------------------------------------------ API
    def reset(self, init_state=None, reference=None):
        c = self.cfg
        if reference is not None:
            self.ref = reference
        elif c.random_reference:
            self.ref = Reference.random(self.rng)
        else:
            self.ref = Reference.paper()
        self.dist_phase = self.rng.uniform(0, 2 * np.pi, 3) if c.random_dist_phase else np.zeros(3)
        if init_state is None:
            ang = self.rng.normal(0, np.deg2rad(c.init_angle_std_deg), 3)
            rate = self.rng.normal(0, c.init_rate_std, 3)
            self.x = np.concatenate([ang, rate])
        else:
            self.x = np.asarray(init_state, dtype=np.float64).copy()
        self.t = 0.0
        self.k = 0
        self.pid.reset()
        self.du_prev = np.zeros(3)
        self.du_dot_prev = np.zeros(3)
        self.u_prev = np.zeros(3)
        return self._obs()

    def step(self, action):
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        du = a * self.scale
        e, edot = self._errors()
        u_pid = self.pid(e, edot, self.x[3:])
        u = u_pid + du                                   # Eq. (3)
        self.x = self.integrate(self.x, u, self.t)
        self.t += c.dt
        self.k += 1

        # reward, Eq. (28) -- evaluated on the error after the step
        e_new, _ = self._errors()
        u_r = u if c.penalize_total_u else du
        u_r_prev = self.u_prev
        r = (-c.kappa * np.abs(e_new).sum()
             - c.chi * (u_r ** 2).sum()
             - c.varpi * ((u_r - u_r_prev) ** 2).sum())
        self.u_prev = u_r.copy()

        self.du_dot_prev = (du - self.du_prev) / c.dt
        self.du_prev = du

        terminated = bool(np.any(np.abs(self.x[:3]) > np.deg2rad(c.max_angle_deg))
                          or np.any(np.abs(self.x[3:]) > c.max_rate)
                          or not np.all(np.isfinite(self.x)))
        if terminated:
            r -= c.term_penalty
        truncated = self.k >= c.max_steps
        info = dict(u=u, u_pid=u_pid, du=du, e=e_new, eta=self.x[:3].copy(), t=self.t)
        return self._obs(), float(r), terminated, truncated, info
