"""Train and evaluate the six fault classifiers on the simulated feeder data.

Split by simulation run (70/15/15, stratified by class); epochs chosen on the
validation split only; noise added to the test windows only."""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fault_sim import CLASSES, WIN, FS, T_INC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "fdd")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)
NC = len(CLASSES)
I_SCALE = 5.0   # currents enter the networks in units of 5 x rated peak


# ---------------------------------------------------------------- data
def load():
    d = np.load(os.path.join(ROOT, "data", "fault_dataset.npz"))
    return {k: d[k] for k in d.files}


def split_runs(y, run, seed=0):
    rng = np.random.default_rng(seed)
    runs = np.unique(run)
    run_cls = np.array([y[run == r][0] for r in runs])
    tr, va, te = [], [], []
    for c in range(NC):
        rr = rng.permutation(runs[run_cls == c])
        n1, n2 = int(0.70 * len(rr)), int(0.85 * len(rr))
        tr += list(rr[:n1]); va += list(rr[n1:n2]); te += list(rr[n2:])
    return np.isin(run, tr), np.isin(run, va), np.isin(run, te), np.array(te)


def add_noise(X, snr_db, rng):
    if snr_db is None:
        return X
    p = np.mean(X ** 2, axis=1, keepdims=True)
    snr = np.asarray(snr_db, float)
    if snr.ndim == 1:
        snr = snr[:, None, None]
    return X + rng.normal(size=X.shape) * np.sqrt(p / 10 ** (snr / 10))


AUGMENT = os.environ.get("FDD_AUGMENT", "1") == "1"


def augment(X, y, rng):
    """Training-time augmentation: one noisy copy of every window, SNR drawn
    uniformly from 20-50 dB (independent of the test noise)."""
    if not AUGMENT:
        return X, y
    Xn = add_noise(X, rng.uniform(20, 50, len(X)), rng).astype(np.float32)
    return np.concatenate([X, Xn]), np.concatenate([y, y])


def prep(X):
    Z = X.copy()
    Z[..., 3:] /= I_SCALE
    return Z


# ---------------------------------------------------------------- features
def features(X):
    """44 hand-crafted features per window (see paper, Table 6)."""
    n = len(X)
    f = []
    f.append(X.mean(1)); f.append(X.std(1)); f.append(np.sqrt((X ** 2).mean(1)))
    f.append(np.abs(X).max(1)); f.append(np.median(np.abs(X - np.median(X, 1, keepdims=True)), 1))
    F1 = np.fft.rfft(X, axis=1)[:, 1, :]           # fundamental (one cycle per window)
    ang = np.angle(F1)
    def wrap(a): return np.angle(np.exp(1j * a))
    f.append(np.stack([wrap(ang[:, 0] - ang[:, 1]), wrap(ang[:, 1] - ang[:, 2]), wrap(ang[:, 2] - ang[:, 0])], 1))
    f.append(np.stack([wrap(ang[:, 3] - ang[:, 4]), wrap(ang[:, 4] - ang[:, 5]), wrap(ang[:, 5] - ang[:, 3])], 1))
    def corr(a, b):
        a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
        return (a * b).sum(1) / (np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1)) + 1e-9)
    f.append(np.stack([corr(X[:, :, k], X[:, :, 3 + k]) for k in range(3)], 1))
    f.append(np.stack([corr(X[:, :, 3], X[:, :, 4]), corr(X[:, :, 4], X[:, :, 5]), corr(X[:, :, 5], X[:, :, 3])], 1))
    v0 = X[:, :, :3].sum(2); i0 = X[:, :, 3:].sum(2)
    f.append(np.stack([np.sqrt((v0 ** 2).mean(1)), np.sqrt((i0 ** 2).mean(1))], 1))
    return np.concatenate(f, 1).astype(np.float32)


# ---------------------------------------------------------------- RMS rule
class RMSRule:
    """Over-current / under-voltage phase selection with a residual-current
    ground test; thresholds tuned on the training split. Cannot output the
    Transient class (it is reported as Normal)."""

    def fit(self, X, y):
        best = (-1, None)
        for ti in (1.3, 1.6, 2.0, 2.5, 3.0):
            for tv in (0.6, 0.7, 0.8, 0.9):
                for tg in (0.1, 0.2, 0.4, 0.8):
                    self.ti, self.tv, self.tg = ti, tv, tg
                    s = f1_score(y, self.predict(X), average="macro")
                    if s > best[0]:
                        best = (s, (ti, tv, tg))
        self.ti, self.tv, self.tg = best[1]
        return self

    def predict(self, X):
        irms = np.sqrt((X[:, :, 3:] ** 2).mean(1)) * np.sqrt(2)   # in pu of rated peak
        vrms = np.sqrt((X[:, :, :3] ** 2).mean(1)) * np.sqrt(2)
        i0 = np.sqrt((X[:, :, 3:].sum(2) ** 2).mean(1)) * np.sqrt(2)
        nph = ((irms > self.ti) | (vrms < self.tv)).sum(1)
        g = i0 > self.tg
        out = np.zeros(len(X), int)
        out[(nph == 1)] = 1
        out[(nph == 2) & ~g] = 2
        out[(nph == 2) & g] = 3
        out[nph == 3] = 4
        return out


# ---------------------------------------------------------------- networks
class CNN(nn.Module):
    def __init__(self, n_feat=0):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(6, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                               nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, NC))

    def forward(self, x, f=None):
        return self.head(self.c(x.transpose(1, 2)).mean(2))


class LSTMNet(nn.Module):
    def __init__(self, n_feat=0):
        super().__init__()
        self.l = nn.LSTM(6, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, NC))

    def forward(self, x, f=None):
        h, _ = self.l(x[:, ::2])          # 5 kHz input sequence (100 steps)
        return self.head(h[:, -1])


class Hybrid(nn.Module):
    """CNN front end -> LSTM over the 50-step feature sequence, fused with an
    MLP embedding of the 44 hand-crafted features."""

    def __init__(self, n_feat=44):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(6, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                               nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
        self.l = nn.LSTM(64, 64, batch_first=True)
        self.fm = nn.Sequential(nn.Linear(n_feat, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, NC))

    def forward(self, x, f):
        z = self.c(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.l(z)
        return self.head(torch.cat([h[:, -1], self.fm(f)], 1))


def train_net(cls, Xtr, Ftr, ytr, Xva, Fva, yva, seed, epochs=40):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = cls(Ftr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, Ft, yt = map(torch.as_tensor, (Xtr, Ftr, ytr))
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(Xt))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            loss = nn.functional.cross_entropy(net(Xt[b], Ft[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        pv = predict_net(net, Xva, Fva)
        f1 = f1_score(yva, pv, average="macro")
        hist.append(f1)
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net, hist


def predict_net(net, X, F):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            out.append(net(torch.as_tensor(X[i:i + 512]), torch.as_tensor(F[i:i + 512])).argmax(1).numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- latency
def sliding_latency(predict_fn, full, y_run, hop=50, k=2):
    """Classify the latest 200 samples every hop samples (5 ms); trip after k
    consecutive fault decisions. Returns latency (ms) per fault run, and whether
    each non-fault run tripped anywhere in its record."""
    i0 = int(T_INC * FS)
    lat, false_trip, correct_type = [], [], []
    ends = np.arange(WIN, full.shape[1] + 1, hop)
    W = np.stack([full[:, e - WIN:e] for e in ends], 1)     # runs, windows, 200, 6
    P = predict_fn(W.reshape(-1, WIN, 6)).reshape(len(full), len(ends))
    for r in range(len(full)):
        is_fault = np.isin(P[r], [1, 2, 3, 4])
        trip = None
        for j in range(k - 1, len(ends)):
            if is_fault[j - k + 1:j + 1].all():
                trip = j
                break
        if y_run[r] in (1, 2, 3, 4):
            if trip is not None and ends[trip] > i0:
                lat.append((ends[trip] - i0) / FS * 1000)
                correct_type.append(P[r, trip] == y_run[r])
            else:
                lat.append(np.inf)
        else:
            false_trip.append(trip is not None)
    return np.array(lat), np.array(false_trip), np.array(correct_type)


def infer_time(fn, x, reps=300):
    for _ in range(20):
        fn(x)
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(x); t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1000)


def main():
    d = load()
    X, y, run, full = d["X"], d["y"], d["run"], d["full"]
    full[:, :, :3] /= 1.0
    mtr, mva, mte, te_runs = split_runs(y, run)
    print("windows train/val/test", mtr.sum(), mva.sum(), mte.sum(), flush=True)
    arng = np.random.default_rng(77)
    Xtr_raw, ytr = augment(X[mtr], y[mtr], arng)
    Xva_raw, yva = augment(X[mva], y[mva], arng)
    sc = StandardScaler().fit(features(Xtr_raw))
    Ftr = sc.transform(features(Xtr_raw)).astype(np.float32)
    Fva = sc.transform(features(Xva_raw)).astype(np.float32)
    Xtr_p = prep(Xtr_raw).astype(np.float32); Xva_p = prep(Xva_raw).astype(np.float32)
    Fs = sc.transform(features(X)).astype(np.float32)
    Xp = prep(X).astype(np.float32)
    np.savez(os.path.join(OUT, "scaler.npz"), mean=sc.mean_, scale=sc.scale_)
    rng = np.random.default_rng(123)
    snrs = [None, 40, 30, 20]
    Xte_noisy = {s: add_noise(X[mte], s, rng).astype(np.float32) for s in snrs}
    Fte_noisy = {s: sc.transform(features(Xte_noisy[s])).astype(np.float32) for s in snrs}
    yte = y[mte]
    res = {}

    def record(name, preds_by_snr, extra=None):
        r = {}
        for s in snrs:
            p = preds_by_snr[s]
            r[str(s)] = dict(acc=float(accuracy_score(yte, p)), f1=float(f1_score(yte, p, average="macro")))
        if extra:
            r.update(extra)
        res.setdefault(name, []).append(r)
        print(name, json.dumps({k: round(v["f1"], 4) for k, v in r.items() if isinstance(v, dict) and "f1" in v}), flush=True)

    # RMS rule
    rule = RMSRule().fit(Xtr_raw, ytr)
    record("RMS threshold", {s: rule.predict(Xte_noisy[s]) for s in snrs},
           dict(params=3, infer_ms=infer_time(rule.predict, X[mte][:1])))
    # classical ML
    rf = RandomForestClassifier(300, random_state=0, n_jobs=4).fit(Ftr, ytr)
    record("Random forest", {s: rf.predict(Fte_noisy[s]) for s in snrs},
           dict(infer_ms=infer_time(lambda x: rf.predict(sc.transform(features(x))), X[mte][:1])))
    best = (-1, None)
    for C in (1, 10, 100):
        m = SVC(C=C, gamma="scale").fit(Ftr, ytr)
        s_ = f1_score(yva, m.predict(Fva), average="macro")
        if s_ > best[0]:
            best = (s_, m)
    svm = best[1]
    record("SVM (RBF)", {s: svm.predict(Fte_noisy[s]) for s in snrs},
           dict(C=float(svm.C), infer_ms=infer_time(lambda x: svm.predict(sc.transform(features(x))), X[mte][:1])))
    # deep models, 3 seeds each
    nets = {}
    for name, cls in (("CNN only", CNN), ("LSTM only", LSTMNet), ("Hybrid CNN-LSTM (proposed)", Hybrid)):
        for seed in range(3):
            t0 = time.time()
            net, hist = train_net(cls, Xtr_p, Ftr, ytr, Xva_p, Fva, yva, seed)
            preds = {s: predict_net(net, prep(Xte_noisy[s]).astype(np.float32), Fte_noisy[s]) for s in snrs}
            x1 = torch.as_tensor(Xp[mte][:1]); f1_ = torch.as_tensor(Fs[mte][:1])
            def fn(x, net=net):
                with torch.no_grad():
                    return net(torch.as_tensor(prep(x).astype(np.float32)),
                               torch.as_tensor(sc.transform(features(x)).astype(np.float32))).argmax(1)
            record(name, preds, dict(seed=seed, best_epoch=int(np.argmax(hist)) + 1, val_f1=float(max(hist)),
                                     params=int(sum(p.numel() for p in net.parameters())),
                                     infer_ms=infer_time(fn, X[mte][:1]), train_s=time.time() - t0))
            if seed == 0:
                nets[name] = (net, fn)
                if "Hybrid" in name:
                    torch.save(net.state_dict(), os.path.join(OUT, "hybrid_s0.pt"))
                    res["confusion_hybrid_clean"] = confusion_matrix(yte, preds[None], labels=range(NC)).tolist()
                    res["confusion_hybrid_20dB"] = confusion_matrix(yte, preds[20], labels=range(NC)).tolist()
    # per-resistance recall of the hybrid (clean test)
    net, fn = nets["Hybrid CNN-LSTM (proposed)"]
    p = predict_net(net, Xp[mte], Fs[mte])
    meta = d["meta"][mte]
    rr = {}
    for rfv in (0.01, 0.1, 1.0, 10.0, 50.0):
        sel = (yte >= 1) & (yte <= 4) & np.isclose(meta[:, 2], rfv)
        rr[str(rfv)] = float((p[sel] == yte[sel]).mean())
    res["hybrid_acc_by_rf"] = rr
    # sliding-window detection on the full test records
    run_ids = np.unique(run)
    y_run = np.array([y[run == r][0] for r in run_ids])
    te_idx = np.flatnonzero(np.isin(run_ids, te_runs))
    for name in ("Hybrid CNN-LSTM (proposed)", "CNN only"):
        net, fn = nets[name]
        lat, ft, ct = sliding_latency(lambda W: fn(W).numpy(), full[te_idx], y_run[te_idx])
        fin = lat[np.isfinite(lat)]
        res.setdefault("detection", {})[name] = dict(
            detected=float(np.isfinite(lat).mean()), median_ms=float(np.median(fin)),
            p95_ms=float(np.percentile(fin, 95)), max_ms=float(fin.max()),
            type_correct_at_trip=float(ct.mean()), false_trip_rate=float(ft.mean()),
            n_fault=int(len(lat)), n_nonfault=int(len(ft)))
        print(name, res["detection"][name], flush=True)
    lat, ft, _ = sliding_latency(rule.predict, full[te_idx], y_run[te_idx])
    fin = lat[np.isfinite(lat)]
    res.setdefault("detection", {})["RMS threshold"] = dict(
        detected=float(np.isfinite(lat).mean()), median_ms=float(np.median(fin)),
        p95_ms=float(np.percentile(fin, 95)), false_trip_rate=float(ft.mean()))
    with open(os.path.join(OUT, "fdd_results.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
