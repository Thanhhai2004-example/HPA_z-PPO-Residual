"""Template for the SITL / HITL experiments of Sec. 4.4-4.5 (PX4 + Gazebo + MAVSDK).

!! UNTESTED TEMPLATE -- this container has no PX4/Gazebo. !!

As in the paper (Sec. 4.5), the off-board controller does NOT send torques: it
sends body-rate commands.  The outer attitude loop is
        omega_cmd = PID_att(e) + residual_RL
and PX4's onboard rate controller tracks omega_cmd.  A policy trained on the
torque-level model of Eq. (1) therefore cannot be used directly; retrain it on a
rate-command model (e.g. replace Eq. (1) by  eta_ddot = (omega_cmd - eta_dot)/tau
with tau ~ 0.05 s plus disturbances), or fine-tune in SITL.

Kept consistent with the training environment (hpa/env.py):
  * PID D term on the measurement, -Kd * eta_dot (EnvConfig.pid_d_on_measurement, the
    project's accepted deviation from Eq. 4).  With --run the setting is read from the
    run's config.json, so the PID here is the PID the policy was trained with;
    without --run it defaults to D on measurement (--pid-d-on-error for Kd * e_dot).
  * eta_dot are Euler-angle rates: PX4 gives body rates (p, q, r), converted with the
    ZYX kinematics; the commanded Euler rates are converted back to body rates.
  * o_t uses the same du / du_dot scaling as training (EnvConfig.normalize_obs).

Run:
  make px4_sitl gz_x500           # in PX4-Autopilot
  python sitl/offboard_mavsdk.py --run runs/hpa_rate
"""
import argparse
import asyncio
import math
import sys
import time
from collections import deque

import numpy as np
import torch

sys.path.insert(0, ".")
from evaluate import load_run  # noqa: E402

from mavsdk import System  # pip install mavsdk
from mavsdk.offboard import AttitudeRate, OffboardError


def reference(t):
    # Sec. 4.4: yaw reference slowed down to respect actuator limits
    A = np.array([math.pi / 18, math.pi / 18, math.pi / 4])
    w = np.array([1.2 * math.pi, 1.2 * math.pi, 0.2 * math.pi])
    ph = np.array([0.0, math.pi / 3, 0.0])
    return A * np.sin(w * t + ph), A * w * np.cos(w * t + ph)


def body_to_euler_rates(eta, pqr):
    """Body rates (p, q, r) -> Euler-angle rates (phi_dot, theta_dot, psi_dot), ZYX order."""
    phi, th = eta[0], eta[1]
    p, q, r = pqr
    return np.array([p + (q * math.sin(phi) + r * math.cos(phi)) * math.tan(th),
                     q * math.cos(phi) - r * math.sin(phi),
                     (q * math.sin(phi) + r * math.cos(phi)) / math.cos(th)])


def euler_to_body_rates(eta, eta_dot):
    """Euler-angle rates -> body rates (p, q, r), ZYX order (inverse of body_to_euler_rates)."""
    phi, th = eta[0], eta[1]
    dphi, dth, dpsi = eta_dot
    return np.array([dphi - dpsi * math.sin(th),
                     dth * math.cos(phi) + dpsi * math.cos(th) * math.sin(phi),
                     -dth * math.sin(phi) + dpsi * math.cos(th) * math.cos(phi)])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


async def main(a):
    model, pc, ec = load_run(a.run) if a.run else (None, None, None)
    H, P, dt = (ec.H, ec.P, ec.dt) if ec else (1, 1, 0.02)
    Kp, Ki, Kd = np.array(a.kp), np.array(a.ki), np.array(a.kd)
    scale = np.array(a.rate_scale)
    d_on_meas = ec.pid_d_on_measurement if ec else not a.pid_d_on_error
    if ec and a.pid_d_on_error and ec.pid_d_on_measurement:
        print("warning: --pid-d-on-error ignored, the run was trained with D on measurement")
    norm_obs = ec.normalize_obs if ec else True
    print(f"PID D term: {'-Kd*eta_dot (measurement)' if d_on_meas else 'Kd*e_dot (error, Eq. 4)'}; "
          f"obs du/du_dot {'normalized' if norm_obs else 'raw'}")

    drone = System()
    await drone.connect(system_address=a.url)
    async for s in drone.core.connection_state():
        if s.is_connected:
            break
    att = {"eta": np.zeros(3), "rate": np.zeros(3)}

    async def att_listener():
        async for e in drone.telemetry.attitude_euler():
            att["eta"] = np.deg2rad([e.roll_deg, e.pitch_deg, e.yaw_deg])

    async def rate_listener():
        async for w in drone.telemetry.attitude_angular_velocity_body():
            att["rate"] = np.array([w.roll_rad_s, w.pitch_rad_s, w.yaw_rad_s])

    asyncio.ensure_future(att_listener()); asyncio.ensure_future(rate_listener())
    await drone.action.arm(); await drone.action.takeoff(); await asyncio.sleep(8)
    await drone.offboard.set_attitude_rate(AttitudeRate(0, 0, 0, a.thrust))
    try:
        await drone.offboard.start()
    except OffboardError as err:
        print("offboard failed", err); return

    hist = deque(maxlen=H); ie = np.zeros(3); du_prev = np.zeros(3); du_dot = np.zeros(3)
    yaw0 = att["eta"][2]; t0 = time.time(); log = []
    while (t := time.time() - t0) < a.duration:
        eta = att["eta"].copy(); eta[2] = wrap(eta[2] - yaw0)
        eta_rate = body_to_euler_rates(eta, att["rate"])          # Euler rates, as in hpa/env.py
        eta_d, etad_d = reference(t)
        e = eta_d - eta; e[2] = wrap(e[2]); edot = etad_d - eta_rate
        ie += e * dt
        w_pid = Kp * e + Ki * ie + (-Kd * eta_rate if d_on_meas else Kd * edot)
        du_o, dud_o = (du_prev / scale, du_dot * dt / scale) if norm_obs else (du_prev, du_dot)
        o = np.concatenate([e, edot, eta, du_o, dud_o]).astype(np.float32)
        if not hist:
            hist.extend([o] * H)
        hist.append(o)
        du = np.zeros(3)
        if model is not None:
            ts = t + dt * np.arange(1, P + 1)
            pr = np.concatenate(reference(ts[:, None])[0:2], -1).reshape(P, 6).astype(np.float32)
            with torch.no_grad():
                mu = model.dist(torch.from_numpy(np.stack(hist))[None], torch.from_numpy(pr)[None]).mean[0].numpy()
            du = mu * scale
        du_dot = (du - du_prev) / dt; du_prev = du
        w_cmd = np.rad2deg(euler_to_body_rates(eta, w_pid + du))  # PX4 expects body rates
        await drone.offboard.set_attitude_rate(AttitudeRate(*w_cmd.tolist(), a.thrust))
        log.append([t, *eta, *eta_d])
        await asyncio.sleep(dt)
    np.save(a.log, np.array(log))
    await drone.offboard.stop(); await drone.action.land()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="udp://:14540")
    ap.add_argument("--run", default=None, help="trained run dir (rate-command model); omit for PID only")
    ap.add_argument("--kp", nargs=3, type=float, default=[6.0, 6.0, 4.0])
    ap.add_argument("--ki", nargs=3, type=float, default=[0.1, 0.1, 0.1])
    ap.add_argument("--kd", nargs=3, type=float, default=[0.05, 0.05, 0.0])
    ap.add_argument("--rate-scale", nargs=3, type=float, default=[0.5, 0.5, 0.5])
    ap.add_argument("--pid-d-on-error", action="store_true",
                    help="PID-only runs: D = Kd*e_dot as in Eq. 4 (default: -Kd*eta_dot, as in training)")
    ap.add_argument("--thrust", type=float, default=0.6)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--log", default="sitl_log.npy")
    asyncio.run(main(ap.parse_args()))
