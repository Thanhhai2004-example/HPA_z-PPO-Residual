"""PPO with clipped surrogate (Eqs. 5-9), GAE, Algorithm 1.

One update = `episodes_per_update` full episodes (paper: 1 episode = 4000 steps),
then K epochs of mini-batch SGD over the collected rollout (SB3 semantics,
which match the Table 1 values: batch 64, K=10, lr 3e-4, clip 0.2, max-grad 0.5).
"""
from __future__ import annotations

import copy
import json
import os
import time
from collections import deque
from dataclasses import dataclass, asdict, field

import numpy as np
import torch

from .env import QuadAttitudeEnv, EnvConfig
from .models import ActorCritic


@dataclass
class PPOConfig:
    arch: str = "hpa"                 # "hpa" | "mlp"
    critic_arch: str | None = None    # default: same as actor
    use_preprocnorm: bool = True
    use_type_enc: bool = True
    d: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 128
    dropout: float = 0.1
    mlp_hidden: int = 256
    batch_size: int = 64
    lr: float = 3e-4
    epochs: int = 10
    max_grad_norm: float = 0.5
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    log_std_init: float = -2.0
    reward_scale: float = 0.1         # rewards are multiplied by this before GAE (raw returns are logged)
    episodes: int = 800
    episodes_per_update: int = 1
    seed: int = 0
    threads: int = 2
    device: str = "auto"              # device for the PPO update ("auto" | "cpu" | "cuda"); rollouts always run on CPU


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


# config fields that may differ between the original run and a resumed run
_RESUME_FREE = {"episodes", "device", "threads"}


class SeqBuilder:
    """Keeps the last H observations; pads the start of an episode with o_0."""

    def __init__(self, H):
        self.H = H
        self.buf = deque(maxlen=H)

    def reset(self, o):
        self.buf.clear()
        for _ in range(self.H):
            self.buf.append(o)

    def push(self, o):
        self.buf.append(o)

    def get(self):
        return np.stack(self.buf, 0)


def build_model(pc: PPOConfig, ec: EnvConfig) -> ActorCritic:
    kw = dict(obs_dim=15, prev_dim=6, H=ec.H, P=ec.P)
    if pc.arch == "hpa" or pc.critic_arch == "hpa":
        kw.update(d=pc.d, n_layers=pc.n_layers, n_heads=pc.n_heads, d_ff=pc.d_ff,
                  dropout=pc.dropout, use_preprocnorm=pc.use_preprocnorm, use_type_enc=pc.use_type_enc)
    if pc.arch == "mlp" or pc.critic_arch == "mlp":
        kw.update(hidden=pc.mlp_hidden)
    return ActorCritic(arch=pc.arch, critic_arch=pc.critic_arch, log_std_init=pc.log_std_init, **kw)


def rollout(model, env, H, deterministic=False, init_state=None, reference=None, record=False):
    """Run one episode. Returns dict of arrays."""
    o = env.reset(init_state=init_state, reference=reference)
    sb = SeqBuilder(H)
    sb.reset(o)
    table = env.full_preview_table(env.cfg.max_steps)
    P = env.cfg.P
    hs, ps, acts, logps, vals, rews, dones = [], [], [], [], [], [], []
    log = dict(t=[], eta=[], eta_d=[], e=[], u=[], du=[], u_pid=[]) if record else None
    ep_ret, k = 0.0, 0
    model.eval()
    while True:
        hist = sb.get()
        prev = table[k + 1:k + 1 + P]
        ht = torch.from_numpy(hist)[None]
        pt = torch.from_numpy(prev)[None]
        a, lp, v = model.act(ht, pt, deterministic=deterministic)
        a = a[0].numpy()
        o, r, term, trunc, info = env.step(a)
        ep_ret += r
        if not record:
            hs.append(hist); ps.append(prev); acts.append(a)
            logps.append(lp.item()); vals.append(v.item()); rews.append(r); dones.append(term)
        else:
            log["t"].append(info["t"]); log["eta"].append(info["eta"]); log["e"].append(info["e"])
            log["eta_d"].append(info["eta"] + info["e"]); log["u"].append(info["u"])
            log["du"].append(info["du"]); log["u_pid"].append(info["u_pid"])
        k += 1
        sb.push(o)
        if term or trunc:
            break
    if record:
        return {kk: np.array(vv) for kk, vv in log.items()} | dict(ep_ret=ep_ret, steps=k, terminated=term)
    # bootstrap value of the final state on truncation
    if term:
        last_v = 0.0
    else:
        with torch.no_grad():
            last_v = model.value(torch.from_numpy(sb.get())[None],
                                 torch.from_numpy(table[k + 1:k + 1 + P])[None]).item()
    return dict(hist=np.array(hs, np.float32), prev=np.array(ps, np.float32),
                act=np.array(acts, np.float32), logp=np.array(logps, np.float32),
                val=np.array(vals, np.float32), rew=np.array(rews, np.float32),
                done=np.array(dones, bool), last_v=last_v, ep_ret=ep_ret, steps=k, terminated=term)


def gae(rew, val, done, last_v, gamma, lam):
    T = len(rew)
    adv = np.zeros(T, np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else val[t + 1]
        nonterm = 0.0 if done[t] else 1.0
        delta = rew[t] + gamma * nv * nonterm - val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + val


def ppo_update(model, opt, batch, pc: PPOConfig, device=torch.device("cpu")):
    N = len(batch["act"])
    # the whole rollout is moved to the update device once (~30 MB for H=64, P=128)
    hist, prev, act, old_lp, adv, ret = (torch.from_numpy(batch[k]).to(device) for k in
                                         ("hist", "prev", "act", "logp", "adv", "ret"))
    model.train()
    stats = dict(pl=[], vl=[], ent=[], kl=[], cf=[])
    for _ in range(pc.epochs):
        perm = torch.randperm(N, device=device)
        for s in range(0, N, pc.batch_size):
            idx = perm[s:s + pc.batch_size]
            if len(idx) < 2:
                continue
            d = model.dist(hist[idx], prev[idx])
            lp = d.log_prob(act[idx]).sum(-1)
            ratio = torch.exp(lp - old_lp[idx])                         # Eq. (5)
            a = adv[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)
            l_clip = torch.min(ratio * a, torch.clamp(ratio, 1 - pc.clip, 1 + pc.clip) * a).mean()  # Eq. (6)
            v = model.value(hist[idx], prev[idx])
            l_vf = ((v - ret[idx]) ** 2).mean()                         # Eq. (8)
            ent = d.entropy().sum(-1).mean()                            # Eq. (9)
            loss = -(l_clip - pc.vf_coef * l_vf + pc.ent_coef * ent)    # maximize Eq. (7)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), pc.max_grad_norm)
            opt.step()
            with torch.no_grad():  # kept as tensors: no GPU->CPU sync per mini-batch
                stats["pl"].append(l_clip.detach()); stats["vl"].append(l_vf.detach())
                stats["ent"].append(ent.detach())
                stats["kl"].append((old_lp[idx] - lp).mean())
                stats["cf"].append(((ratio - 1).abs() > pc.clip).float().mean())
    return {k: torch.stack(v).mean().item() for k, v in stats.items()}


def _atomic_save(obj, path, saver):
    """Write to a temp file then rename, so a crash never leaves a half-written file."""
    tmp = path + ".tmp"
    saver(obj, tmp)
    os.replace(tmp, path)


def _save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f)


def _hms(sec: float) -> str:
    sec = int(round(max(sec, 0)))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def _run_title(pc: PPOConfig) -> str:
    if pc.arch == "mlp":
        return "PPO-MLP"
    if pc.use_preprocnorm and pc.use_type_enc:
        return "HPA-PPO"
    off = [n for n, on in (("PreProcNorm", pc.use_preprocnorm), ("TypeEnc", pc.use_type_enc)) if not on]
    return "HPA-PPO ablation: no " + ", no ".join(off)


def _print_header(pc: PPOConfig, ec: EnvConfig, device, out_dir: str):
    # ASCII only: Windows PowerShell 5.1 consoles may not encode other characters
    title = f" {_run_title(pc)} training "
    bar = "=" * max(50, len(title) + 10)
    onoff = lambda b: "on" if b else "off"
    print(title.center(len(bar), "="), flush=True)
    print(f"arch={pc.arch}  PreProcNorm={onoff(pc.use_preprocnorm)}  TypeEnc={onoff(pc.use_type_enc)}  "
          f"H={ec.H}  P={ec.P}  episodes={pc.episodes}  steps/ep={ec.max_steps}  seed={pc.seed}", flush=True)
    print(f"device: {device} (update) / cpu (rollout)     out: {out_dir}", flush=True)
    print(f"(full config saved in {os.path.join(out_dir, 'config.json')})", flush=True)
    print(bar, flush=True)


def train(pc: PPOConfig, ec: EnvConfig, out_dir: str, log_every: int = 1, eval_fn=None, resume: bool = False):
    """Rollouts run on a CPU copy (`actor`); the PPO update runs on `device` (`model`).
    After every update the weights are copied back to `actor`, so the semantics are
    identical to using a single network.

    resume=True continues from <out_dir>/state.pt (weights, Adam state, log, RNG states)."""
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(pc.threads)
    torch.manual_seed(pc.seed)
    np.random.seed(pc.seed)
    device = resolve_device(pc.device)
    env = QuadAttitudeEnv(ec, seed=pc.seed)
    model = build_model(pc, ec)          # built on CPU first: same init as before, regardless of device
    actor = copy.deepcopy(model)         # CPU copy used for rollouts (deepcopy consumes no RNG)
    actor.eval()
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=pc.lr, eps=1e-5)

    cfg = dict(ppo=asdict(pc), env=asdict(ec))
    cfg_path = os.path.join(out_dir, "config.json")
    state_path = os.path.join(out_dir, "state.pt")
    hist_log, best, t_prev = [], -np.inf, 0.0
    if resume and os.path.exists(state_path):
        old = json.load(open(cfg_path))
        diff = [f"ppo.{k}" for k in cfg["ppo"] if k not in _RESUME_FREE and old["ppo"].get(k) != cfg["ppo"][k]]
        diff += [f"env.{k}" for k in cfg["env"] if json.loads(json.dumps(old["env"].get(k))) !=
                 json.loads(json.dumps(cfg["env"][k]))]
        if diff:
            raise ValueError(f"--resume: config differs from the saved run in {diff}")
        s = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        actor.load_state_dict(s["model"])
        hist_log, best = s["hist_log"], s["best"]
        t_prev = hist_log[-1]["time"] if hist_log else 0.0
        torch.set_rng_state(s["torch_rng"])
        if s.get("cuda_rng") is not None and device.type == "cuda":
            torch.cuda.set_rng_state(s["cuda_rng"], device)
        np.random.set_state(s["np_rng"])
        env.rng.bit_generator.state = s["env_rng"]
        print(f"Resumed at episode {len(hist_log)}/{pc.episodes}  (from {state_path})", flush=True)
    elif resume:
        if os.path.exists(os.path.join(out_dir, "train_log.json")):
            raise FileNotFoundError(f"--resume: {out_dir} has a previous run but no state.pt "
                                    "(made before --resume existed); refusing to overwrite it")
        print(f"--resume: no {state_path}, starting from scratch", flush=True)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    _print_header(pc, ec, device, out_dir)

    t0 = time.time() - t_prev
    ep = len(hist_log)
    ep_start, t_start = ep, time.time()      # for the ETA (speed measured in this session only)
    tag = "MLP" if pc.arch == "mlp" else "HPA"
    w = len(str(pc.episodes))
    while ep < pc.episodes:
        rolls = []
        for _ in range(pc.episodes_per_update):
            rolls.append(rollout(actor, env, ec.H))
            ep += 1
        for r in rolls:
            r["adv"], r["ret"] = gae(r["rew"] * pc.reward_scale, r["val"], r["done"], r["last_v"], pc.gamma, pc.lam)
        batch = {k: np.concatenate([r[k] for r in rolls]) for k in
                 ("hist", "prev", "act", "logp", "adv", "ret")}
        st = ppo_update(model, opt, batch, pc, device)
        actor.load_state_dict(model.state_dict())   # GPU -> CPU copy of the new weights
        std = actor.log_std.exp().mean().item()
        for r in rolls:
            rec = dict(episode=len(hist_log) + 1, ret=r["ep_ret"], steps=r["steps"],
                       terminated=bool(r["terminated"]), time=time.time() - t0, **st, std=std)
            hist_log.append(rec)
        _atomic_save(hist_log, os.path.join(out_dir, "train_log.json"), _save_json)
        _atomic_save(actor.state_dict(), os.path.join(out_dir, "last.pt"), torch.save)
        mean_recent = np.mean([h["ret"] for h in hist_log[-10:]])
        if mean_recent > best and len(hist_log) >= 5:
            best = mean_recent
            _atomic_save(actor.state_dict(), os.path.join(out_dir, "best.pt"), torch.save)
        _atomic_save(dict(model=actor.state_dict(), opt=opt.state_dict(), hist_log=hist_log, best=best,
                          torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                          np_rng=np.random.get_state(), env_rng=env.rng.bit_generator.state),
                     state_path, torch.save)
        if ep % log_every == 0 or ep >= pc.episodes:
            elapsed = time.time() - t0
            eta = (time.time() - t_start) / (ep - ep_start) * (pc.episodes - ep)
            best_s = f"{best:10.1f}" if np.isfinite(best) else f"{'-':>10s}"
            print(f"[{tag}] Ep {ep:{w}d}/{pc.episodes} | Reward {rolls[-1]['ep_ret']:10.1f} | Best10 {best_s} | "
                  f"Steps {rolls[-1]['steps']:4d} | ValLoss {st['vl']:8.3f} | KL {st['kl']:.4f} | "
                  f"Clip {st['cf']:.3f} | Std {std:.3f} | Time {_hms(elapsed)} | ETA {_hms(eta)}", flush=True)
    bar = "=" * 16
    print(f"{bar} DONE: {len(hist_log)}/{pc.episodes} episodes in {_hms(time.time() - t0)} {bar}", flush=True)
    print(f"best model: {os.path.join(out_dir, 'best.pt')}   log: {os.path.join(out_dir, 'train_log.json')}",
          flush=True)
    return actor, hist_log
