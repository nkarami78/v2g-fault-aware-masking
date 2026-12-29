"""Scenario F: L-G fault (1 ohm) during 20 kW V2G discharge. The hybrid
classifier runs on a sliding window (hop 5 ms); after k = 2 consecutive fault
decisions the shield forces the idle action. The PWM is blocked after the
measured worst-case computing time, an assumed 1 ms of communication and one
control period (0.1 ms). The record is re-simulated with the block applied."""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fault_sim as FS_
import train_fdd as T

ROOT = T.ROOT
R1 = os.path.join(ROOT, "results", "r1")
T_COMM, T_PWM = 1e-3, 1e-4


def main():
    from sklearn.preprocessing import StandardScaler
    z = np.load(os.path.join(R1, "scaler.npz"))
    sc = StandardScaler(); sc.mean_, sc.scale_ = z["mean"], z["scale"]
    sc.var_ = sc.scale_ ** 2; sc.n_features_in_ = len(sc.mean_)
    net = T.Hybrid(44)
    net.load_state_dict(torch.load(os.path.join(R1, "hybrid_rand.pt")))
    net.eval()

    def classify(W):
        with torch.no_grad():
            return net(torch.as_tensor(T.prep(W).astype(np.float32)),
                       torch.as_tensor(sc.transform(T.features(W)).astype(np.float32))).argmax(1).numpy()

    t_end = 0.09
    t_comp = json.load(open(os.path.join(R1, "fdd_timing.json")))["total"][2] / 1000   # worst case (s)
    out = {}
    for case, (ev, rf, ang) in {"LG_1ohm": ("LG", 1.0, 90), "LLG_0.1ohm": ("LLG", 0.1, 0)}.items():
        sig = FS_.simulate(20, ang, ev, rf, 0, 1.0, np.random.default_rng(1), t_end=t_end, record_charger=True)
        z = sig[:, :6].copy(); z[:, :3] /= FS_.VM; z[:, 3:] /= FS_.I_RATED_PK
        hop, i0 = 50, int(FS_.T_INC * FS_.FS)
        ends = np.arange(FS_.WIN, len(z) + 1, hop)
        P = classify(np.stack([z[e - FS_.WIN:e] for e in ends]))
        isf = np.isin(P, [1, 2, 3, 4])
        trip = next(j for j in range(1, len(ends)) if isf[j - 1] and isf[j] and ends[j] > i0)
        t_trip = ends[trip] / FS_.FS
        t_block = t_trip + t_comp + T_COMM + T_PWM
        sig2 = FS_.simulate(20, ang, ev, rf, 0, 1.0, np.random.default_rng(1), t_block=t_block,
                            t_end=t_end, record_charger=True)
        out[case] = dict(t_inc=FS_.T_INC, t_trip=t_trip, t_block=t_block,
                         latency_ms=(t_block - FS_.T_INC) * 1000, detect_ms=(t_trip - FS_.T_INC) * 1000,
                         decisions=[(float(e / FS_.FS), int(p)) for e, p in zip(ends, P)],
                         class_at_trip=FS_.CLASSES[int(P[trip])],
                         t=(np.arange(len(sig2)) / FS_.FS).tolist(),
                         v=sig2[:, :3].tolist(), i_feeder=sig2[:, 3:6].tolist(), i_charger=sig2[:, 6:].tolist())
        print(case, "trip at %.1f ms after inception, class %s" % ((t_trip - FS_.T_INC) * 1000, out[case]["class_at_trip"]))
    with open(os.path.join(ROOT, "results", "r1", "scenario_f.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
