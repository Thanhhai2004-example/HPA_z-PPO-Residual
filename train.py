"""Train HPA-PPO / PPO-MLP / ablations.

Examples
--------
# exact paper configuration (Table 1 + Table 2) -- needs a GPU / a lot of CPU time
py -3.11 train.py --arch hpa --preset paper --seed 0 --out runs/hpa_paper_s0

# standard MLP PPO baseline (same flattened input)
py -3.11 train.py --arch mlp --preset paper --seed 0 --out runs/ppo_paper_s0

# ablations of Sec. 4.2.1 (Fig. 5 uses 400 episodes)
py -3.11 train.py --arch hpa --no-preprocnorm --no-type-enc --episodes 400 --out runs/abl_none_s0
py -3.11 train.py --arch hpa --no-preprocnorm               --episodes 400 --out runs/abl_type_s0
py -3.11 train.py --arch hpa --no-type-enc                  --episodes 400 --out runs/abl_ppn_s0

# reduced CPU preset (old demo runs, now in archive/fast_preset_2026-11-18/runs/)
py -3.11 train.py --arch hpa --preset fast --episodes 80 --out runs/hpa_fast

Never reuse an existing --out folder without --resume: it is overwritten.
"""
import argparse
import sys

from hpa.env import EnvConfig
from hpa.ppo import PPOConfig, train

PRESETS = {
    # Table 1 / Table 2 of the paper
    "paper": dict(env=dict(H=64, P=128), ppo=dict(batch_size=64, epochs=10)),
    # cheaper variant for CPU-only machines
    "fast": dict(env=dict(H=16, P=32), ppo=dict(batch_size=64, epochs=4, critic_arch="mlp", lr=1e-3, ent_coef=0.0)),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="hpa", choices=["hpa", "mlp"])
    ap.add_argument("--preset", default="paper", choices=list(PRESETS))
    ap.add_argument("--episodes", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-preprocnorm", action="store_true")
    ap.add_argument("--no-type-enc", action="store_true")
    ap.add_argument("--critic", default=None, choices=[None, "hpa", "mlp"])
    ap.add_argument("--H", type=int); ap.add_argument("--P", type=int)
    ap.add_argument("--epochs", type=int); ap.add_argument("--batch-size", type=int)
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--lr", type=float); ap.add_argument("--ent-coef", type=float)
    ap.add_argument("--random-reference", action="store_true")
    ap.add_argument("--raw-obs", action="store_true", help="feed raw du, du_dot as in the paper")
    ap.add_argument("--penalize-du-only", action="store_true",
                    help="reward penalizes only the residual du (old default) instead of total u (paper Eq. 28)")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--random-dist-phase", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="device for the PPO update (rollouts always on CPU)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/state.pt")
    a = ap.parse_args(argv)

    pre = PRESETS[a.preset]
    ec = EnvConfig(**pre["env"])
    pc = PPOConfig(arch=a.arch, episodes=a.episodes, seed=a.seed, threads=a.threads, device=a.device, **pre["ppo"])
    if a.arch == "mlp":
        pc.critic_arch = "mlp"
    if a.critic: pc.critic_arch = a.critic
    if a.H: ec.H = a.H
    if a.P: ec.P = a.P
    if a.epochs: pc.epochs = a.epochs
    if a.batch_size: pc.batch_size = a.batch_size
    if a.dropout is not None: pc.dropout = a.dropout
    if a.lr: pc.lr = a.lr
    if a.ent_coef is not None: pc.ent_coef = a.ent_coef
    pc.use_preprocnorm = not a.no_preprocnorm
    pc.use_type_enc = not a.no_type_enc
    ec.random_reference = a.random_reference
    ec.normalize_obs = not a.raw_obs
    ec.penalize_total_u = not a.penalize_du_only
    if a.max_steps: ec.max_steps = a.max_steps
    ec.random_dist_phase = a.random_dist_phase
    # a short header is printed by train(); the full configuration goes to <out>/config.json
    train(pc, ec, a.out, resume=a.resume)


if __name__ == "__main__":
    main(sys.argv[1:])
