"""Phase-domain circuit model of the charger feeder for fault-data generation.

  grid source (415 V, SCR 20, X/R 10, solidly grounded)
     |-- R_s + L_s --> bus B  [measurement: v_B(abc), feeder current i_f(abc)]
                         |-- switched capacitor bank (transient class)
                         |-- feeder cable R_f + L_f --> node F (charger terminal)
                                                         |-- charger: controlled current source
                                                         |-- local load 5 kW (+15 kW RL load switched)
                                                         |-- fault branch (L-G, L-L, L-L-G, L-L-L)

Backward-Euler companion models at 10 us, output averaged to 10 kHz.
Output: data/fault_dataset.npz with windows X (N, 200, 6), labels, run ids,
and metadata (fault resistance, inception angle, operating point).
"""
import math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["Normal", "L-G", "L-L", "L-L-G", "L-L-L", "Transient"]

VLL, F0, S_RATED = 415.0, 50.0, 20e3
VM = VLL * math.sqrt(2 / 3)
I_RATED_PK = S_RATED / (1.5 * VM)          # 39.3 A
DT = 1e-5
FS = 10e3
SUB = int(round(1 / (FS * DT)))             # 10 sub-steps per output sample
T_INC = 0.03                                # event inception time
T_END = 0.06
WIN = 200


def network(scr=20.0, xr=10.0, cable_m=50.0, load_kw=5.0):
    zs = VLL ** 2 / (scr * S_RATED)
    rs = zs / math.sqrt(1 + xr ** 2)
    ls = rs * xr / (2 * math.pi * F0)
    return dict(rs=rs, ls=ls, rf=0.02 * cable_m / 50, lf=20e-6 * cable_m / 50,
                r_base=VLL ** 2 / (1e3 * max(load_kw, 1e-3)), r_sw=VLL ** 2 / 15e3 * 0.9,
                l_sw=VLL ** 2 / 15e3 * math.sqrt(1 - 0.81) / (2 * math.pi * F0),
                c_bank=120e-6)


def simulate(p_kw, angle_deg, event, rf_fault=1.0, phase_shift=0, v_scale=1.0, rng=None,
             t_block=None, t_end=None, record_charger=False, net=None, loc="F", pf_deg=0.0):
    """event: 'none', 'LG', 'LL', 'LLG', 'LLL', 'cap', 'load', 'reverse'."""
    n = network(**(net or {}))
    phi = math.radians(pf_deg)
    fo = 3 if loc == "F" else 0      # faulted node: charger terminal F or bus B
    th0 = math.radians(angle_deg) - 2 * math.pi * F0 * T_INC  # phase-a angle at inception
    gs = 1.0 / (n["rs"] + n["ls"] / DT)
    gf = 1.0 / (n["rf"] + n["lf"] / DT)
    gl = 1.0 / (n["r_sw"] + n["l_sw"] / DT)
    gc = n["c_bank"] / DT
    i_s = np.zeros(3); i_f = np.zeros(3); i_l = np.zeros(3); v_c = np.zeros(3)
    # pre-load the inductor currents with the steady state to shorten start-up
    ph = np.array([0, -2 * math.pi / 3, 2 * math.pi / 3])
    order = np.roll(np.arange(3), phase_shift)    # which physical phase is "a" for the fault
    i_pk = 1000 * p_kw / (1.5 * VM)               # charger current amplitude, + = export
    steps = int(round((T_END if t_end is None else t_end) / DT))
    out = np.zeros((steps // SUB, 9 if record_charger else 6))
    acc = np.zeros(out.shape[1])
    harm = rng.uniform(0, 0.02) if rng is not None else 0.0
    for k in range(steps):
        t = k * DT
        after = t >= T_INC
        e = v_scale * VM * np.cos(2 * math.pi * F0 * t + th0 + ph) \
            + harm * VM * np.cos(5 * (2 * math.pi * F0 * t + th0 + ph))
        # charger current reference, in phase with the source voltage
        p_now = -p_kw if (event == "reverse" and after) else p_kw
        ic = (1000 * p_now / (1.5 * VM)) * np.cos(2 * math.pi * F0 * t + th0 + ph + phi)
        if t_block is not None and t >= t_block:
            ic = np.zeros(3)                  # PWM blocked: charger current ceases
        # assemble 6x6 nodal system: nodes B (0..2), F (3..5)
        G = np.zeros((6, 6)); I = np.zeros(6)
        for x in range(3):
            b, f = x, 3 + x
            # source branch: i_s(n+1) = gs*(e - vB) + hs, hs = gs*(ls/DT)*i_s(n)
            hs = gs * (n["ls"] / DT) * i_s[x]
            G[b, b] += gs; I[b] += gs * e[x] + hs
            # feeder branch B->F
            hf = gf * (n["lf"] / DT) * i_f[x]
            G[b, b] += gf; G[b, f] -= gf; G[f, f] += gf; G[f, b] -= gf
            I[b] -= hf; I[f] += hf
            # base load at F
            G[f, f] += 1.0 / n["r_base"]
            # charger injection
            I[f] += ic[x]
            if after and event == "load":
                hl = gl * (n["l_sw"] / DT) * i_l[x]
                G[f, f] += gl; I[f] -= hl
            if after and event == "cap":
                G[b, b] += gc; I[b] += gc * v_c[x]
        if after and event in ("LG", "LL", "LLG", "LLL"):
            g = 1.0 / rf_fault
            a, bb, c = fo + order[0], fo + order[1], fo + order[2]
            if event == "LG":
                G[a, a] += g
            elif event == "LLG":
                G[a, a] += g; G[bb, bb] += g
            elif event == "LL":
                G[a, a] += g; G[bb, bb] += g; G[a, bb] -= g; G[bb, a] -= g
            elif event == "LLL":   # star of three resistors, star point floating
                idx = [a, bb, c]
                for p in idx:
                    for q in idx:
                        G[p, q] += (g if p == q else 0.0) - g / 3.0
        v = np.linalg.solve(G, I)
        vB, vF = v[:3], v[3:]
        i_s = gs * (e - vB) + gs * (n["ls"] / DT) * i_s
        i_f = gf * (vB - vF) + gf * (n["lf"] / DT) * i_f
        if after and event == "load":
            i_l = gl * vF + gl * (n["l_sw"] / DT) * i_l
        if after and event == "cap":
            v_c = vB.copy()
        acc[:3] += vB; acc[3:6] += i_f
        if record_charger:
            acc[6:] += ic
        if (k + 1) % SUB == 0:
            out[k // SUB] = acc / SUB
            acc[:] = 0
    return out


def run_job(job):
    rid, cls, p_kw, ang, rf, ev, shift, vs, seed, n_win = job
    rng = np.random.default_rng(seed)
    sig = simulate(p_kw, ang, ev, rf, shift, vs, rng)
    sig[:, :3] /= VM
    sig[:, 3:] /= I_RATED_PK
    i0 = int(T_INC * FS)
    wins = []
    for _ in range(n_win):
        if cls == 0:
            s = int(rng.integers(0, sig.shape[0] - WIN + 1))
        else:   # window holds 5-15 ms of post-event data
            s = i0 - WIN + int(rng.integers(50, 151))
        wins.append(sig[s:s + WIN])
    return rid, cls, np.array(wins, np.float32), sig.astype(np.float32)


def build_jobs():
    rng = np.random.default_rng(7)
    ops = [s * p for s in (-1, 1) for p in (5, 10, 15, 20)]   # G2V (<0) and V2G
    angles = list(range(0, 360, 30))
    rfs = [0.01, 0.1, 1.0, 10.0, 50.0]
    jobs, rid = [], 0
    for cls, ev in ((1, "LG"), (2, "LL"), (3, "LLG"), (4, "LLL")):
        for rf in rfs:
            for ang in angles:
                for p in ops:
                    jobs.append((rid, cls, p, ang, rf, ev, int(rng.integers(3)),
                                 float(rng.uniform(0.95, 1.05)), int(rng.integers(1 << 30)), 4))
                    rid += 1
    for i in range(480):
        p = ops[i % 8]
        jobs.append((rid, 0, p, float(rng.uniform(0, 360)), 1.0, "none", 0,
                     float(rng.uniform(0.95, 1.05)), int(rng.integers(1 << 30)), 4)); rid += 1
    for i in range(480):
        ev = ("cap", "load", "reverse")[i % 3]
        jobs.append((rid, 5, ops[(i // 3) % 8], angles[(i // 24) % 12], 1.0, ev, 0,
                     float(rng.uniform(0.95, 1.05)), int(rng.integers(1 << 30)), 4)); rid += 1
    return jobs


def main(n_proc=3):
    from multiprocessing import Pool
    jobs = build_jobs()
    X, y, run, meta, full = [], [], [], [], []
    with Pool(n_proc) as pool:
        for k, (rid, cls, w, sig) in enumerate(pool.imap(run_job, jobs, chunksize=8)):
            j = jobs[rid]
            for x in w:
                X.append(x); y.append(cls); run.append(rid)
                meta.append((j[2], j[3], j[4]))
            full.append(sig)
            if k % 200 == 0:
                print(k, len(jobs), flush=True)
    np.savez_compressed(os.path.join(ROOT, "data", "fault_dataset.npz"), X=np.array(X), y=np.array(y),
                        run=np.array(run), meta=np.array(meta), full=np.array(full),
                        t_inc=T_INC, fs=FS)
    print("saved", len(X))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
