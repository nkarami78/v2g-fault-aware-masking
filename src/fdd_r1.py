"""Revision studies on the fault classifier.
  gen    shifted test sets and a training set with randomized feeders
  train  retrain hybrid and random forest on the randomized feeders, test all
  trip   decision rule (k), false trips, high-resistance faults, timing
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fault_sim as F

ROOT = F.ROOT
OUT = os.path.join(ROOT, "results", "r1"); os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(ROOT, "data", "fault_r1.npz")
EV = {1: ["LG"], 2: ["LL"], 3: ["LLG"], 4: ["LLL"], 0: ["none"], 5: ["cap", "load", "reverse"]}
SETS = {"Nominal": {}, "SCR 50": dict(net=dict(scr=50.0)), "SCR 5": dict(net=dict(scr=5.0)), "SCR 2": dict(net=dict(scr=2.0)),
        "X/R 3": dict(net=dict(xr=3.0)), "Cable 200 m": dict(net=dict(cable_m=200.0)), "Load 15 kW": dict(net=dict(load_kw=15.0)),
        "Fault at bus B": dict(loc="B"), "PF 0.9 lag": dict(pf_deg=-25.8), "PF 0.9 lead": dict(pf_deg=25.8)}


def sim(j):
    st, cls, ev, p, ang, rf, sh, vs, seed, kw = j
    rng = np.random.default_rng(seed)
    z = F.simulate(p, ang, ev, rf, sh, vs, rng, **kw)
    z[:, :3] /= F.VM; z[:, 3:] /= F.I_RATED_PK
    i0 = int(F.T_INC * F.FS)
    w = []
    for _ in range(4):
        s = int(rng.integers(0, len(z) - F.WIN + 1)) if cls == 0 else i0 - F.WIN + int(rng.integers(50, 151))
        w.append(z[s:s + F.WIN])
    return np.array(w, np.float32), z.astype(np.float32)


def draw(rng, cls, kw, st):
    ev = EV[cls][int(rng.integers(len(EV[cls])))]
    p = float(rng.choice([-1, 1]) * rng.uniform(4, 20))
    return (st, cls, ev, p, float(rng.uniform(0, 360)), float(10 ** rng.uniform(-2, np.log10(50))), int(rng.integers(3)),
            float(rng.uniform(.95, 1.05)), int(rng.integers(1 << 30)), kw)


def gen():
    rng = np.random.default_rng(31)
    J = []
    for i, (nm, kw) in enumerate(SETS.items()):
        J += [draw(rng, c, kw, i) for c in range(6) for _ in range(40)]
    for c in range(6):
        for _ in range(480 if c else 720):
            kw = dict(net=dict(scr=float(np.exp(rng.uniform(np.log(2), np.log(50)))), xr=float(rng.uniform(2, 12)),
                               cable_m=float(rng.uniform(20, 250)), load_kw=float(rng.uniform(1, 16))),
                      loc="B" if rng.random() < 0.3 else "F", pf_deg=float(rng.uniform(-30, 30)))
            J.append(draw(rng, c, kw, -1))
    with Pool(int(os.environ.get("NPROC", 3))) as pool:
        R = pool.map(sim, J, chunksize=8)
    np.savez_compressed(DATA, X=np.array([r[0] for r in R]), full=np.array([r[1] for r in R]), st=np.array([j[0] for j in J]),
                        y=np.array([j[1] for j in J]), rf=np.array([j[5] for j in J]))
    print("saved", len(J))


def genlong():
    """Independent records with 80 ms after inception, for the decision-rule study."""
    F.T_END = 0.11
    rng = np.random.default_rng(97); J = []
    for g, nm in ((0, "Nominal"), (1, None), (2, "SCR 2")):
        for c in range(6):
            for _ in range(50 if c in (1, 2, 3, 4) else 100):
                kw = SETS[nm] if nm else dict(net=dict(scr=float(np.exp(rng.uniform(np.log(2), np.log(50)))), xr=float(rng.uniform(2, 12)),
                                                       cable_m=float(rng.uniform(20, 250)), load_kw=float(rng.uniform(1, 16))),
                                              loc="B" if rng.random() < 0.3 else "F", pf_deg=float(rng.uniform(-30, 30)))
                J.append(draw(rng, c, kw, g))
    with Pool(int(os.environ.get("NPROC", 3)), initializer=_long) as pool:
        R = pool.map(sim, J, chunksize=8)
    np.savez_compressed(DATA.replace("r1", "r1_long"), full=np.array([r[1] for r in R]), st=np.array([j[0] for j in J]),
                        y=np.array([j[1] for j in J]), rf=np.array([j[5] for j in J]))
    print("saved", len(J))


def _long():
    F.T_END = 0.11


# ------------------------------------------------------------------ models
def scaler(path):
    from sklearn.preprocessing import StandardScaler
    z = np.load(path); sc = StandardScaler(); sc.mean_, sc.scale_ = z["mean"], z["scale"]
    sc.var_ = sc.scale_ ** 2; sc.n_features_in_ = len(sc.mean_)
    return sc


def hybrid(path, scp):
    import torch, train_fdd as T
    net = T.Hybrid(44); net.load_state_dict(torch.load(path)); net.eval(); sc = scaler(scp)
    def f(W):
        out = []
        with torch.no_grad():
            for i in range(0, len(W), 2048):
                w = W[i:i + 2048]
                out.append(net(torch.as_tensor(T.prep(w).astype(np.float32)),
                               torch.as_tensor(sc.transform(T.features(w)).astype(np.float32))).argmax(1).numpy())
        return np.concatenate(out)
    return f


def train():
    import joblib, torch, train_fdd as T
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import f1_score
    d = np.load(DATA); X, y, st, rf = d["X"], d["y"], d["st"], d["rf"]
    o = np.load(os.path.join(ROOT, "data", "fault_dataset.npz"))
    mtr, mva, mte, _ = T.split_runs(o["y"], o["run"])          # same split as the original study
    rng = np.random.default_rng(3)
    r = np.flatnonzero(st == -1); r = rng.permutation(r)
    n1, n2 = int(.7 * len(r)), int(.85 * len(r)); tr, va, te = r[:n1], r[n1:n2], r[n2:]
    cat = lambda i, m: (np.concatenate([o["X"][m], X[i].reshape(-1, F.WIN, 6)]), np.concatenate([o["y"][m], np.repeat(y[i], 4)]))
    Xt, yt = T.augment(*cat(tr, mtr), rng); Xv, yv = T.augment(*cat(va, mva), rng)
    sc = StandardScaler().fit(T.features(Xt))
    np.savez(os.path.join(OUT, "scaler.npz"), mean=sc.mean_, scale=sc.scale_)
    Ft, Fv = [sc.transform(T.features(a)).astype(np.float32) for a in (Xt, Xv)]
    net, _ = T.train_net(T.Hybrid, T.prep(Xt).astype(np.float32), Ft, yt, T.prep(Xv).astype(np.float32), Fv, yv, 0)
    torch.save(net.state_dict(), os.path.join(OUT, "hybrid_rand.pt"))
    forest = RandomForestClassifier(300, random_state=0, n_jobs=4).fit(Ft, yt)
    joblib.dump(forest, os.path.join(OUT, "forest_rand.joblib"))
    Xo, yo = T.augment(o["X"][mtr], o["y"][mtr], np.random.default_rng(77))
    sco = scaler(os.path.join(T.OUT, "scaler.npz"))
    fo = RandomForestClassifier(300, random_state=0, n_jobs=4).fit(sco.transform(T.features(Xo)).astype(np.float32), yo)
    M = {"Hybrid, nominal training": hybrid(os.path.join(T.OUT, "hybrid_s0.pt"), os.path.join(T.OUT, "scaler.npz")),
         "Random forest, nominal training": lambda W: fo.predict(sco.transform(T.features(W)).astype(np.float32)),
         "Hybrid, randomized training": hybrid(os.path.join(OUT, "hybrid_rand.pt"), os.path.join(OUT, "scaler.npz")),
         "Random forest, randomized training": lambda W: forest.predict(sc.transform(T.features(W)).astype(np.float32))}
    tests = {nm: np.flatnonzero(st == i) for i, nm in enumerate(SETS)}; tests["Randomized feeders (held out)"] = te
    res = {}
    for m, f in M.items():
        for nm, i in tests.items():
            W = X[i].reshape(-1, F.WIN, 6); Y = np.repeat(y[i], 4)
            P = f(W); Pn = f(T.add_noise(W, 30, np.random.default_rng(9)).astype(np.float32))
            isf = lambda a: (a >= 1) & (a <= 4)
            res.setdefault(m, {})[nm] = dict(f1=100 * f1_score(Y, P, average="macro"), f1_30=100 * f1_score(Y, Pn, average="macro"),
                                             miss=100 * float(np.mean(~isf(P)[isf(Y)])), false=100 * float(np.mean(isf(P)[~isf(Y)])))
        res[m]["Original test split"] = dict(f1=100 * f1_score(o["y"][mte], f(o["X"][mte]), average="macro"))
        print(m, {k: round(v["f1"], 1) for k, v in res[m].items()}, flush=True)
    json.dump(res, open(os.path.join(OUT, "fdd_shift.json"), "w"))
    np.save(os.path.join(OUT, "te_rand.npy"), te)


def trip():
    import torch, train_fdd as T
    d = np.load(DATA.replace("r1", "r1_long"))
    recs = {nm: tuple(d[a][d["st"] == g] for a in ("full", "y", "rf"))
            for g, nm in enumerate(("nominal feeder", "randomized feeders", "weak grid (SCR 2)"))}
    models = {"nominal training": hybrid(os.path.join(T.OUT, "hybrid_s0.pt"), os.path.join(T.OUT, "scaler.npz")),
              "randomized training": hybrid(os.path.join(OUT, "hybrid_rand.pt"), os.path.join(OUT, "scaler.npz"))}
    i0, hop, out = int(F.T_INC * F.FS), 50, {}
    for mn, f in models.items():
        for rn, (full, y, rf) in recs.items():
            # random phase between fault inception and the 5 ms decision clock
            off = np.random.default_rng(1).integers(0, hop, len(full))
            nd = (full.shape[1] - F.WIN - hop) // hop + 1
            ends = F.WIN + off[:, None] + hop * np.arange(nd)[None]
            noisy = T.add_noise(full, 40, np.random.default_rng(2)).astype(np.float32)
            W = np.stack([noisy[r, e - F.WIN:e] for r in range(len(full)) for e in ends[r]])
            P = f(W).reshape(len(full), nd); isf = (P >= 1) & (P <= 4); flt = (y >= 1) & (y <= 4)
            for k in range(1, 6):
                run = np.stack([isf[:, a:nd - k + 1 + a] for a in range(k)]).all(0)
                e = ends[:, k - 1:]
                post = run & (e > i0)
                hit = post.any(1); t = np.where(hit, (np.take_along_axis(e, post.argmax(1)[:, None], 1)[:, 0] - i0) / 10, np.inf)
                g = flt & hit
                byr = {lab: 100 * float(hit[flt & (rf >= a) & (rf < b)].mean()) for lab, a, b in
                       (("<=1", 0, 1.5), ("1-10", 1.5, 10.5), ("10-50", 10.5, 51)) if (flt & (rf >= a) & (rf < b)).any()}
                out[f"{mn}|{rn}|{k}"] = dict(det=100 * float(hit[flt].mean()), med=float(np.median(t[g])), p95=float(np.percentile(t[g], 95)),
                                             ft_normal=100 * float(run.any(1)[y == 0].mean()), ft_trans=100 * float(run.any(1)[y == 5].mean()),
                                             byr=byr, n=[int(flt.sum()), int((y == 0).sum()), int((y == 5).sum())])
        # long fault-free operation: stationary waveforms with fresh noise at every window
        for rn, (full, y, _) in recs.items():
            N = full[y == 0][:72]; rng = np.random.default_rng(4); nw = 1200
            cnt = {k: 0 for k in range(1, 6)}; bad = 0
            for z in N:
                base = np.stack([z[s:s + F.WIN] for s in (0, 50, 100, 150)])
                W = T.add_noise(np.tile(base, (nw // 4, 1, 1)), 40, rng).astype(np.float32)
                p = f(W); q = (p >= 1) & (p <= 4); bad += q.any()
                run_len = 0
                for b in q:
                    run_len = run_len + 1 if b else 0
                    for k in cnt: cnt[k] += run_len == k
            out[f"{mn}|{rn}|long"] = dict(minutes=len(N) * nw * 0.005 / 60, trips=cnt, points=len(N), points_bad=int(bad))
        print(mn, "done", flush=True)
    json.dump(out, open(os.path.join(OUT, "fdd_trip.json"), "w"))
    for k, v in out.items(): print(k, v)


def timing():
    import torch, train_fdd as T
    torch.set_num_threads(1)
    net = T.Hybrid(44); net.load_state_dict(torch.load(os.path.join(OUT, "hybrid_rand.pt"))); net.eval(); sc = scaler(os.path.join(OUT, "scaler.npz"))
    x = np.load(DATA)["X"][5][:1]; tf, ti = [], []
    with torch.no_grad():
        for q in range(5200):
            a = time.perf_counter(); fe = sc.transform(T.features(x)).astype(np.float32); z = T.prep(x).astype(np.float32); b = time.perf_counter()
            net(torch.as_tensor(z), torch.as_tensor(fe)).argmax(1).item(); c = time.perf_counter()
            if q >= 200: tf.append(b - a); ti.append(c - b)
    q = lambda v: [float(np.percentile(np.array(v) * 1e3, p)) for p in (50, 99, 100)]
    r = dict(feat=q(tf), infer=q(ti), total=q(np.add(tf, ti)))
    json.dump(r, open(os.path.join(OUT, "fdd_timing.json"), "w")); print(r)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        globals()[a]()
