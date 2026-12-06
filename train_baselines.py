"""DDPG / TD3 / SAC / DQN baselines of Sec. 4.2.2 using Stable-Baselines3.

pip install stable-baselines3
python train_baselines.py --algo sac --episodes 400 --seed 0 --out runs/sac

All algorithms see the same flattened history+preview observation, the same
residual action and the same reward as HPA-PPO.  Episode returns are written to
<out>/train_log.json in the same format as train.py (episode, ret, steps, time)
so plot scripts can overlay them (Fig. 6).

DQN: plain SB3 DQN over a joint discretisation, 5 levels per axis -> 5^3 = 125
actions.  The paper cites [36] (Action Branching Architectures, i.e. Branching
DQN with one head per axis) but does not give details; this is a documented
deviation (see README, section 4).

Checkpoints: <out>/model_latest.zip every --save-every episodes, <out>/model.zip
at the end.  The replay buffer is NOT saved (~2.8 GB), so an interrupted run
cannot be resumed exactly; it has to be restarted.
"""
import argparse
import json
import os
import time

import numpy as np
from stable_baselines3 import DDPG, TD3, SAC, DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise

from hpa.env import EnvConfig
from hpa.gym_env import QuadAttitudeGym


class EpisodeLogger(BaseCallback):
    def __init__(self, out_dir, save_every=10):
        super().__init__()
        self.out_dir, self.save_every = out_dir, save_every
        self.path = os.path.join(out_dir, "train_log.json")
        self.log, self.ret, self.steps = [], 0.0, 0
        self.t0 = time.time()

    def _save_latest(self):
        # write to a temp file then rename so a crash never leaves a broken file
        # (SB3 only appends ".zip" when the name has no suffix, so give the full name)
        tmp = os.path.join(self.out_dir, "model_latest.tmp.zip")
        self.model.save(tmp)
        os.replace(tmp, os.path.join(self.out_dir, "model_latest.zip"))

    def _on_step(self):
        self.ret += float(self.locals["rewards"][0])
        self.steps += 1
        if self.locals["dones"][0]:
            self.log.append(dict(episode=len(self.log) + 1, ret=self.ret, steps=self.steps,
                                 time=time.time() - self.t0))
            print(f"ep {len(self.log)} ret {self.ret:.1f} steps {self.steps} t {time.time() - self.t0:.1f}s", flush=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.log, f)
            os.replace(tmp, self.path)
            if self.save_every and len(self.log) % self.save_every == 0:
                self._save_latest()
            self.ret, self.steps = 0.0, 0
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["ddpg", "td3", "sac", "dqn"])
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--P", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=4000, help="steps per episode (paper: 4000); smaller only for smoke tests")
    ap.add_argument("--out", required=True)
    # SB3 default (1e6) needs ~13.8 GB RAM with the 1728-d flattened observation; 2e5 ~ 2.8 GB
    ap.add_argument("--buffer-size", type=int, default=200_000)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--save-every", type=int, default=10, help="save model_latest.zip every N episodes (0 = off)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ec = EnvConfig(H=a.H, P=a.P, max_steps=a.max_steps)
    env = QuadAttitudeGym(ec, discrete_levels=5 if a.algo == "dqn" else 0, seed=a.seed)
    common = dict(learning_rate=3e-4, gamma=0.99, batch_size=64, verbose=0, seed=a.seed,
                  buffer_size=a.buffer_size, device=a.device)
    if a.algo == "ddpg":
        model = DDPG("MlpPolicy", env, action_noise=NormalActionNoise(np.zeros(3), 0.1 * np.ones(3)), **common)
    elif a.algo == "td3":
        model = TD3("MlpPolicy", env, action_noise=NormalActionNoise(np.zeros(3), 0.1 * np.ones(3)), **common)
    elif a.algo == "sac":
        model = SAC("MlpPolicy", env, **common)
    else:
        model = DQN("MlpPolicy", env, **common)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(dict(algo=a.algo, seed=a.seed, buffer_size=a.buffer_size, device=a.device,
                       episodes=a.episodes, env=ec.__dict__), f, indent=2)
    model.learn(total_timesteps=a.episodes * ec.max_steps,
                callback=EpisodeLogger(a.out, a.save_every))
    model.save(os.path.join(a.out, "model"))


if __name__ == "__main__":
    main()
