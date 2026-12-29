"""Train DQN, DDQN, the proposed teacher-guided DDQN with action masking,
and the proposed agent without the mask (ablation), 5 seeds each, plus a
sensitivity study on the wear weight. Runs in parallel processes."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ev_env as E
import benchmarks as B

ROOT = E.ROOT
OUT = os.path.join(ROOT, "results", os.environ.get("RL_DIR", "rl_r1"))
os.makedirs(OUT, exist_ok=True)

HP = dict(buffer=50_000, batch=64, gamma=1.0, lr=3e-4, target_every=200,
          passes=int(os.environ.get("RL_PASSES", 60)), eps_start=1.0, eps_end=0.05, explore_frac=0.5,
          lam_im=0.5, im_frac=0.5, margin=0.8, reward_scale=1.0, warmup=1000, train_every=2)

CONFIGS = {
    "dqn": dict(double=False, imitation=False, mask=True),
    "ddqn": dict(double=True, imitation=False, mask=True),
    "imit": dict(double=True, imitation=True, mask=True),          # DDQN + imitation of the MPC
    "nomask": dict(double=True, imitation=False, mask=False),      # fixed violation penalty
    "risk": dict(double=True, imitation=False, mask=True, risk=True),   # DDQN + departure-risk features
    "lagr": dict(double=True, imitation=False, mask=False, lagrangian=True),  # adaptive penalty
}
N_OBS = 8
VIOL_TARGET = 0.002     # Lagrangian: target share of inadmissible requests
DUAL_STEP = 5.0         # Lagrangian: multiplier step per pass
EXPORT_TAG = "" if E.EXPORT == "retail" else "_" + E.EXPORT


class QNet(nn.Module):
    def __init__(self, n_in=N_OBS, n_out=E.N_ACT):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                               nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_out))

    def forward(self, x):
        return self.f(x)


def n_obs(name):
    return N_OBS + (5 if CONFIGS[name].get("risk") else 0)


def tag_of(name, seed, deg, gamma=HP["gamma"], kappa=1.0):
    return f"{name}{EXPORT_TAG}_s{seed}_deg{deg}_g{gamma}_k{kappa}"


def common(kappa=1.0):
    data = E.load_data(kappa)
    train, test = E.split_days(data)
    allp = np.concatenate([data["price"][i] for i in train])
    lo, hi = np.percentile(allp, [30, 80])
    return data, train, test, float(allp.mean()), float(allp.std()), float(lo), float(hi)


def greedy(net, obs, mask, use_mask):
    with torch.no_grad():
        q = net(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
    raw = int(np.argmax(q))
    if use_mask:
        q = np.where(mask, q, -np.inf)
    return int(np.argmax(q)), raw


def evaluate(net, sessions, mu, sd, use_mask, lam=None, **envkw):
    env = E.V2GEnv(mu, sd, lam=lam, use_mask=use_mask, **envkw)
    logs, interv, steps, ret = [], 0, 0, 0.0
    for s in sessions:
        obs = env.reset(s)
        done = False
        while not done:
            m = env.admissible()
            a, raw = greedy(net, obs, m, use_mask)
            interv += int(not m[raw])
            steps += 1
            obs, r, done, _ = env.step(a)
            ret += r
        logs.append(dict(env.log))
    return logs, dict(ret=ret / len(sessions), interv=interv / steps)


def run(args):
    name, seed, lam_deg, gamma, kappa = args
    tag = tag_of(*args)
    if os.path.exists(os.path.join(OUT, tag + "_curve.json")):
        return tag + " (exists)"
    cfg = CONFIGS[name]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data, train, test, mu, sd, lo, hi = common(kappa)
    lam = dict(E.LAMBDA)
    lam["deg"] = lam_deg
    teacher = B.MPCTeacher(coarse=True)
    env = E.V2GEnv(mu, sd, lam=lam, use_mask=cfg["mask"], risk_obs=bool(cfg.get("risk")))
    nobs = n_obs(name)
    val_sessions = E.make_sessions(data, train[::7], np.random.default_rng(999))

    net, tgt = QNet(nobs), QNet(nobs)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=HP["lr"])

    N = HP["buffer"]
    S = np.zeros((N, nobs), np.float32); S2 = np.zeros((N, nobs), np.float32)
    A = np.zeros(N, np.int64); AT = np.zeros(N, np.int64)
    R = np.zeros(N, np.float32); D = np.zeros(N, np.float32)
    M = np.zeros((N, E.N_ACT), bool); M2 = np.zeros((N, E.N_ACT), bool)
    ptr = size = 0

    # total steps, for the exploration and imitation schedules
    mean_n = np.mean([x.n for x in E.make_sessions(data, np.repeat(train, 3), np.random.default_rng(1))])
    est_steps = HP["passes"] * len(train) * mean_n
    t_step, curves = 0, []
    t0 = time.time()
    for p in range(HP["passes"]):
        viol0, steps0 = 0, t_step
        sessions = E.make_sessions(data, rng.permutation(train), rng)
        for sess in sessions:
            obs = env.reset(sess)
            m = env.admissible()
            done = False
            v_before = 0
            while not done:
                frac = t_step / est_steps
                eps = max(HP["eps_end"], HP["eps_start"] - (HP["eps_start"] - HP["eps_end"]) * frac / HP["explore_frac"])
                a_t = teacher.act(env) if cfg["imitation"] else 0
                if rng.random() < eps:
                    a = int(rng.choice(np.flatnonzero(m))) if cfg["mask"] else int(rng.integers(E.N_ACT))
                else:
                    a, _ = greedy(net, obs, m, cfg["mask"])
                obs2, r, done, _ = env.step(a)
                viol0 += int(not m[a])
                m2 = env.admissible() if not done else np.ones(E.N_ACT, bool)
                S[ptr], A[ptr], AT[ptr], R[ptr], S2[ptr], D[ptr] = obs, a, a_t, r * HP["reward_scale"], obs2, float(done)
                M[ptr], M2[ptr] = m, m2
                ptr = (ptr + 1) % N; size = min(size + 1, N)
                obs, m = obs2, m2
                t_step += 1
                if size >= HP["warmup"] and t_step % HP["train_every"] == 0:
                    idx = rng.integers(0, size, HP["batch"])
                    s_b = torch.as_tensor(S[idx]); s2_b = torch.as_tensor(S2[idx])
                    a_b = torch.as_tensor(A[idx]); r_b = torch.as_tensor(R[idx]); d_b = torch.as_tensor(D[idx])
                    m2_b = torch.as_tensor(M2[idx]); m_b = torch.as_tensor(M[idx])
                    q = net(s_b)
                    q_sa = q.gather(1, a_b[:, None])[:, 0]
                    with torch.no_grad():
                        q2_t = tgt(s2_b)
                        if cfg["mask"]:
                            q2_t = q2_t.masked_fill(~m2_b, -1e9)
                        if cfg["double"]:
                            q2_o = net(s2_b)
                            if cfg["mask"]:
                                q2_o = q2_o.masked_fill(~m2_b, -1e9)
                            nxt = q2_t.gather(1, q2_o.argmax(1, keepdim=True))[:, 0]
                        else:
                            nxt = q2_t.max(1).values
                        y = r_b + gamma * (1 - d_b) * nxt
                    loss = ((y - q_sa) ** 2).mean()
                    if cfg["imitation"]:
                        lam_im = HP["lam_im"] * max(0.0, 1.0 - frac / HP["im_frac"])
                        if lam_im > 0:
                            at_b = torch.as_tensor(AT[idx])
                            marg = HP["margin"] * (1 - torch.nn.functional.one_hot(at_b, E.N_ACT).float())
                            qm = q + marg
                            if cfg["mask"]:
                                qm = qm.masked_fill(~m_b, -1e9)
                            j_e = qm.max(1).values - q.gather(1, at_b[:, None])[:, 0]
                            loss = loss + lam_im * j_e.mean()
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                    opt.step()
                    if t_step % HP["target_every"] == 0:
                        tgt.load_state_dict(net.state_dict())
        rate = viol0 / max(1, t_step - steps0)
        _, st = evaluate(net, val_sessions, mu, sd, cfg["mask"], lam=lam, risk_obs=bool(cfg.get("risk")))
        if cfg.get("lagrangian"):   # dual ascent on the greedy policy's inadmissible-request rate
            lam["viol"] = float(np.clip(lam["viol"] + DUAL_STEP * (st["interv"] - VIOL_TARGET), 0.0, 10.0))
            env.lam = lam
        st.update(pass_=p + 1, steps=t_step, train_viol_rate=rate, lam_viol=lam["viol"])
        curves.append(st)
        print(f"{tag} pass {p+1}: ret {st['ret']:.3f} "
              f"interv {st['interv']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    torch.save(net.state_dict(), os.path.join(OUT, tag + ".pt"))
    with open(os.path.join(OUT, tag + "_curve.json"), "w") as f:
        json.dump(dict(curve=curves, steps=t_step, seconds=time.time() - t0), f)
    return tag


def job_list(which):
    d, g = E.LAMBDA["deg"], HP["gamma"]
    if E.EXPORT != "retail":
        return [(n, s, d, g, 1.0) for n in ("ddqn", "risk") for s in range(5)]
    main_ = [(n, s, d, g, 1.0) for n in ("imit", "lagr", "nomask", "risk", "ddqn", "dqn") for s in range(5)]
    gamma = [(n, s, d, x, 1.0) for x in (0.95, 0.98) for n in ("ddqn", "risk") for s in range(5)]
    econ = [("risk", s, x, g, k) for x in (0.02, 0.04, 0.08) for k in (0.6, 0.8, 1.0) for s in range(3)
            if (x, k) != (0.02, 1.0)]
    return dict(main=main_, gamma=gamma, econ=econ, all=main_ + gamma + econ)[which]


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "quick":
        jobs = [(sys.argv[2], 0, 0.02, HP["gamma"], 1.0)]
    else:
        jobs = job_list(sys.argv[1] if len(sys.argv) > 1 else "all")
    with Pool(min(int(os.environ.get("NPROC", 10)), len(jobs))) as pool:
        for tag in pool.imap_unordered(run, jobs, chunksize=1):
            print("done", tag, flush=True)
