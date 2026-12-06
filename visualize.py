"""3-D replay of the Sec. 4.3 scenario (Fig. 7) with PyBullet - rendering only.

The trajectories are produced exactly as in evaluate.py (same load_run, same
rollout, zero initial state, seed 123, deterministic policy), so what is shown
matches fig7_tracking.png / metrics.json.  PyBullet does not simulate anything.

py -3.11 visualize.py --mode gui                          # PID + evaluate.DEFAULT_RUNS
py -3.11 visualize.py --mode video --out results/attitude.mp4
py -3.11 visualize.py --from-npz traj.npz --mode video --out attitude.mp4   # replay saved trajectories

Each quad (red arms = front) is drawn with a thin black "reference" cross
(yellow pointer = reference heading) at the reference attitude eta_d(t).
"""
import argparse
import os
import sys
import time

import numpy as np

from hpa.env import QuadAttitudeEnv, EnvConfig
from hpa.ppo import rollout


def make_trajectories(run_specs, ckpt, seconds):
    from evaluate import load_run, ZeroPolicy  # same data path as evaluate.py
    ctrls = [("PID", ZeroPolicy(), EnvConfig())]
    for spec in run_specs:
        name, path = spec.split("=", 1)
        m, _, ec = load_run(path, ckpt)
        ctrls.append((name, m, ec))
    names, etas, t, ref = [], [], None, None
    for name, m, ec in ctrls:
        lg = rollout(m, QuadAttitudeEnv(ec, seed=123), ec.H, deterministic=True, init_state=np.zeros(6), record=True)
        msk = lg["t"] <= seconds + 1e-9
        if t is None:
            t, ref = lg["t"][msk], lg["eta_d"][msk]
        elif len(lg["t"][msk]) != len(t) or not np.allclose(lg["eta_d"][msk], ref):
            sys.exit(f"{name}: different time grid / reference than PID - cannot show side by side")
        names.append(name)
        etas.append(lg["eta"][msk])
    return names, t, np.stack(etas), ref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", help="NAME=path (PID is always added; default: the paper-preset "
                                                "runs of evaluate.DEFAULT_RUNS; --runs with no value = PID only)")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--mode", default="gui", choices=["gui", "video"])
    ap.add_argument("--out", default="results/attitude.mp4", help="video file (mode=video)")
    ap.add_argument("--seconds", type=float, default=10.0, help="time window (Fig. 7 uses 10 s)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time, 0.25 = 4x slower)")
    ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--exaggerate", type=float, default=1.0, help="multiply ALL angles for display only")
    ap.add_argument("--no-ghost", action="store_true", help="hide the reference cross")
    ap.add_argument("--save-npz", help="also save the trajectories to this .npz")
    ap.add_argument("--from-npz", help="replay trajectories from an .npz instead of running models")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args(argv)

    if a.from_npz:
        z = np.load(a.from_npz, allow_pickle=False)
        names, t, etas, ref = list(z["names"]), z["t"], z["etas"], z["ref"]
    else:
        if a.runs is None:
            from evaluate import DEFAULT_RUNS, HERE
            a.runs = [f"{n}={os.path.join(HERE, p)}" for n, p in (s.split("=", 1) for s in DEFAULT_RUNS)]
        names, t, etas, ref = make_trajectories(a.runs, a.ckpt, a.seconds)
    if a.save_npz:
        np.savez(a.save_npz, names=np.array(names), t=t, etas=etas, ref=ref)
        print("saved", a.save_npz)

    dt = float(np.median(np.diff(t)))
    stride = max(1, int(round(1.0 / (a.fps * dt))))
    idx = np.arange(0, len(t), stride)
    k = a.exaggerate
    print(f"{len(names)} quads {names}, {t[-1]:.2f} s, dt {dt * 1e3:.1f} ms, every {stride} steps -> {len(idx)} frames"
          + (f", angles x{k:g} (display only)" if k != 1 else ""), flush=True)

    from viz.scene import BulletScene
    scene = BulletScene(names, mode=a.mode, ghost=not a.no_ghost, width=a.width, img_height=a.height)
    legend = ["red arms = front   black cross + yellow pointer = reference attitude"]
    if k != 1:
        legend.append(f"angles exaggerated x{k:g} for display")
    try:
        if a.mode == "gui":
            frame_dt = stride * dt / a.speed
            t_next = time.perf_counter()
            for i in idx:
                scene.set_frame(t[i], k * etas[:, i], k * ref[i])
                t_next += frame_dt
                time.sleep(max(0.0, t_next - time.perf_counter()))
            print("done - close the PyBullet window or press Ctrl+C", flush=True)
            while True:
                time.sleep(0.2)
        else:
            import imageio.v2 as imageio
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            out_fps = a.fps * a.speed
            t0 = time.time()
            with imageio.get_writer(a.out, fps=out_fps, codec="libx264", quality=8, macro_block_size=8) as w:
                for n, i in enumerate(idx):
                    scene.set_frame(t[i], k * etas[:, i], k * ref[i])
                    w.append_data(scene.capture(t[i], legend))
                    if n % 100 == 0:
                        print(f"  frame {n}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)
            print(f"wrote {a.out} ({len(idx)} frames @ {out_fps:g} fps, {time.time() - t0:.0f}s)")
    except KeyboardInterrupt:
        pass
    finally:
        scene.close()


if __name__ == "__main__":
    main(sys.argv[1:])
