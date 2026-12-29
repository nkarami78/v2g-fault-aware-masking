"""Evaluation of all supervisors for the revised paper. Usage:
    python eval_r1.py <block> ...      blocks: see BLOCKS; results/r1/<block>.json
"""
import json, os, sys
import numpy as np
import torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ev_env as E
import benchmarks as B
from train_rl import QNet, common, greedy, n_obs, tag_of, CONFIGS, HP, OUT as RLDIR

OUT = os.path.join(E.ROOT, "results", "r1"); os.makedirs(OUT, exist_ok=True)
NP = int(os.environ.get("NPROC", 10))
NAME = {"unc": "Uncontrolled", "rule": "Rule-based", "mpc": "MPC", "smpc": "Stochastic MPC", "dp": "Optimum",
        "umpc": "MPC, charging only", "usmpc": "Stochastic MPC, charging only", "udp": "Optimum, charging only",
        "dqn": "DQN", "ddqn": "DDQN", "risk": "Departure-aware DDQN", "imit": "DDQN + MPC imitation",
        "nomask": "DDQN, no mask", "lagr": "Lagrangian DDQN, no mask"}
_C = {}


def ctx(kappa):
    if kappa not in _C:
        torch.set_num_threads(1)
        _C[kappa] = common(kappa)
    return _C[kappa]


def one(job):
    """job: ctl, chunk of session indices, session kwargs, env kwargs, options."""
    ctl, idx, skw, ekw, o = job
    data, train, test, mu, sd, lo, hi = ctx(o.get("kappa", 1.0))
    skw = dict(skw); amb = skw.pop("ambient", None); season = skw.pop("season", None)
    days = np.repeat(test if season is None else train[np.isin(train % 7, (0, 3, 5))][-117:], 3)
    ss = E.make_sessions(data, days, np.random.default_rng(2025), **skw)
    lam = dict(E.LAMBDA)
    lam["deg"] = o.get("deg", lam["deg"])
    kind, seed = (ctl.split("#") + ["0"])[:2]
    learned = kind in CONFIGS
    net = None
    if learned:
        p = os.path.join(RLDIR, tag_of(kind, int(seed), o.get("train_deg", lam["deg"]), o.get("gamma", HP["gamma"]),
                                       o.get("train_kappa", o.get("kappa", 1.0))) + ".pt")
        net = QNet(n_obs(kind)); net.load_state_dict(torch.load(p)); net.eval()
    out = []
    for q in idx:
        s = ss[q]
        if amb is not None:      # synthetic hot day: mean, amplitude (deg C), hottest at 15:00
            s.tamb = amb[0] + amb[1] * np.cos(2 * np.pi * (s.hour - 15) / 24)
            raw = s._raw
            hrs = np.arange(len(raw[2]))
            s._raw = (raw[0], raw[1], amb[0] + amb[1] * np.cos(2 * np.pi * (hrs - 15) / 24))
        env = E.V2GEnv(mu, sd, lam=lam, use_mask=not learned or CONFIGS[kind]["mask"],
                       risk_obs=learned and bool(CONFIGS[kind].get("risk")), prior_tag=o.get("prior", "2019"),
                       rng=np.random.default_rng(1000 + q), **ekw)
        rk = {}
        if amb is not None:
            rk["t_init"] = s.tamb[0] + amb[2]
        fr = np.random.default_rng(5000 + q)
        if o.get("fault"):       # one temporary fault of the given length at a random step
            f0 = int(fr.integers(0, s.n)); fl = o["fault"]
            rk["fault_flag"] = lambda k, f0=f0, fl=fl: f0 <= k < f0 + fl
        cnt = dict(ov=0, n=0)
        if learned:
            obs, done = env.reset(s, **rk), False
            while not done:
                m = env.admissible()
                a, raw_a = greedy(net, obs, m, CONFIGS[kind]["mask"])
                obs, _, done, _ = env.step(a)
        else:
            if kind in ("unc", "rule"):
                c = E.Uncontrolled() if kind == "unc" else E.Teacher(lo, hi)
            else:
                c = B.Planner(kind.lstrip("u"), v2g=not kind.startswith("u"), lam=lam, prior_tag=o.get("prior", "2019"))
            env.reset(s, **rk); done = False
            while not done:
                _, _, done, _ = env.step(c.act(env))
        L = dict(env.log)
        L["n"] = s.n; L["q"] = int(q); L["soc0"] = s.soc0
        h = np.array(env.hist, float)
        L["soc_mean"] = float(h[:, 3].mean()); L["t_mean"] = float(h[:, 4].mean())
        L["soc_rng"] = float(np.ptp(np.r_[s.soc0, h[:, 3]]))
        if o.get("hist"):
            L["hist"] = h.tolist(); L["t0"] = s.t0; L["info"] = s.info
        out.append({k: (v.item() if hasattr(v, "item") else v) for k, v in L.items()})
    return out


def runs(specs, nq=273):
    """specs: list of (key, ctl, skw, ekw, o); returns {key: {ctl: per-session columns}}."""
    jobs, own = [], []
    for sp in specs:
        kind = sp[1].split("#")[0]
        size = 13 if kind in ("smpc", "usmpc") else 46 if kind in ("mpc", "dp", "umpc", "udp") else 273
        for i in range(0, nq, size):
            jobs.append((sp[1], list(range(i, min(nq, i + size))), sp[2], sp[3], sp[4])); own.append((sp[0], sp[1]))
    order = sorted(range(len(jobs)), key=lambda j: "smpc" not in jobs[j][0])
    res = {}
    with Pool(min(NP, len(jobs))) as pool:
        got = pool.map(one, [jobs[j] for j in order], chunksize=1)
    for j, g in zip(order, got):
        res.setdefault(own[j], []).extend(g)
    out = {}
    for (key, ctl), rows in res.items():
        rows.sort(key=lambda r: r["q"])
        out.setdefault(key, {})[ctl] = {c: [r[c] for r in rows] for c in rows[0]}
    return out


BASE = ["unc", "rule", "mpc", "smpc", "dp"]
seeds = lambda *k, n=5: [f"{x}#{s}" for x in k for s in range(n)]


def grid(cells, ctls):
    return [(key, c, skw, ekw, o) for key, skw, ekw, o in cells for c in ctls]


CELL = lambda k, s=None, e=None, o=None: (k, s or {}, e or {}, o or {})
AG = seeds("dqn", "ddqn", "risk", "imit", "nomask", "lagr")
HOT = dict(ambient=(38.0, 7.0, 3.0))   # 31-45 deg C day, pack 3 K above ambient at arrival
SENS = {"Noise": dict(soc_sd=0.01, t_sd=0.5), "SOC bias +3%": dict(soc_bias=0.03), "SOC bias -3%": dict(soc_bias=-0.03),
        "Temp. bias -3 K": dict(t_bias=-3.0), "One-step delay": dict(delay=1),
        "All (+3%)": dict(soc_bias=0.03, soc_sd=0.01, t_bias=-3.0, t_sd=0.5, delay=1),
        "All (-3%)": dict(soc_bias=-0.03, soc_sd=0.01, t_bias=-3.0, t_sd=0.5, delay=1)}
MG = dict(soc=0.05, t=4.0)
BLOCKS = {
    "main": lambda: grid([CELL("B", o=dict(hist=1))], BASE + ["umpc", "usmpc", "udp"] + AG),
    "info": lambda: grid([CELL("retro", dict(info="retro")), CELL("actual", dict(info="actual"))],
                         BASE + seeds("ddqn", "risk", "imit")),
    "gamma": lambda: grid([CELL(f"g{g}", o=dict(gamma=g)) for g in (0.95, 0.98)], seeds("ddqn", "risk")),
    "soc0": lambda: grid([CELL(f"soc{x}", dict(soc0=x)) for x in (0.3, 0.5, 0.7)], BASE + seeds("ddqn", "risk")),
    "param": lambda: grid([CELL(f"p{f}", e=dict(r_int=f, r_th=E.R_TH * f)) for f in (0.8, 1.2)]
                          + [CELL("q0.85", e=dict(q_ah=E.Q_AH * 0.85, r_int=1.3))], BASE + seeds("ddqn", "risk")),
    "sensor": lambda: grid([CELL(f"{h}|{k}|{m}", HOT if h == "hot" else {}, dict(sens=v, margin=MG if m else None))
                            for h in ("test", "hot") for k, v in SENS.items() for m in (0, 1)],
                           ["rule", "mpc", "smpc"] + seeds("risk", n=3)),
    "hot": lambda: grid([CELL("hot", HOT), CELL("hot30", dict(HOT, soc0=0.3))], BASE + seeds("ddqn", "risk")),
    "caps": lambda: grid([CELL(f"scr{k}", e=dict(cap_chg=c, cap_dis=d))   # from results/r1/grid_map.json
                          for k, c, d in (("1.5", 10.0, 0.0), ("2", 15.0, 5.0), ("3", 20.0, 15.0))],
                         BASE + seeds("risk")),
    "fault": lambda: grid([CELL(f"f{n}", o=dict(fault=n)) for n in (1, 2, 4)], ["unc", "mpc", "smpc"] + seeds("risk")),
    "shift": lambda: grid([CELL(f"x{x}", dict(stay_scale=x)) for x in (0.7, 0.85, 1.15)], BASE + seeds("risk")),
    "econ": lambda: grid([CELL(f"d{d}|k{k}", o=dict(deg=d, kappa=k)) for d in (0.0, 0.02, 0.04, 0.06, 0.08)
                          for k in (0.6, 0.7, 0.8, 0.9, 1.0)], ["mpc", "smpc", "dp"])
            + grid([CELL(f"d{d}|k1.0", o=dict(deg=d)) for d in (0.0, 0.02, 0.04, 0.06, 0.08)], ["unc", "umpc", "usmpc", "udp"]),
    "econrl": lambda: grid([CELL(f"d{d}|k{k}", o=dict(deg=d, kappa=k)) for d in (0.02, 0.04, 0.08) for k in (0.6, 0.8, 1.0)],
                   seeds("risk", n=3)),
    # second site: departure statistics learned at that site, or carried over from Caltech
    "jpl": lambda: grid([CELL("own", dict(tag="jpl2019"), o=dict(prior="jpl2019")),
                         CELL("caltech", dict(tag="jpl2019", prior_tag="2019"))], BASE + seeds("ddqn", "risk")),
    "lmp": lambda: grid([CELL("G")], BASE + ["usmpc", "udp"]),
    "lmprl": lambda: grid([CELL("G")], seeds("ddqn", "risk")),
}

if __name__ == "__main__":
    for b in sys.argv[1:]:
        r = runs(BLOCKS[b]())
        with open(os.path.join(OUT, b + ".json"), "w") as f:
            json.dump(r, f)
        print("saved", b, flush=True)
        for key, d in r.items():
            for c, L in d.items():
                if "#" not in c or c.endswith("#0"):
                    print(f"{key:28s} {c:8s} J {np.mean(L['obj']):6.3f} short {np.mean(L['short_kwh']):5.2f} exp {np.mean(L['export']):5.2f} "
                          f"viol {sum(L['violations'])} dep_fail {len(L['dep_ok']) - sum(L['dep_ok'])} "
                          f"br {sum(L['br_soc'])}/{sum(L['br_t'])}/{sum(L['br_i'])} tmax {max(L['tmax']):.1f} tm {sum(L['t_masked'])}")
