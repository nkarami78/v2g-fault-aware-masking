"""Switched model of the grid-side two-level VSC with LCL filter, SRF-PLL,
DC-link voltage loop and dq current loops (sampled at the switching
frequency with one-sample computation delay). The battery-side DC/DC stage
is represented by its averaged DC-link power injection.

Run as a script to produce results/converter.json and trace files.
"""
import json, math, os, sys
import numpy as np
from scipy.linalg import expm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

NOM = dict(
    vll=415.0, f=50.0, scr=20.0, xr=10.0, s_rated=20e3,
    L1=5e-3, R1=0.05, L2=3e-3, R2=0.03, Cf=1.5e-6, Rd=11.8,
    Cdc=5600e-6, Vdc_ref=800.0, fsw=10e3, dt=1e-6,
    tau_dc=0.02, i_lim=50.0,
    # battery-side bidirectional half-bridge DC/DC stage (used when dcdc=True)
    dcdc=False, Lb=2e-3, RLb=0.02, fsw_b=20e3, voc=350.4, rb=0.130,
)


def gains(p):
    """Controller gains, designed on the nominal plant."""
    vm = p["vll"] * math.sqrt(2 / 3)
    wc = 2 * math.pi * float(p.get("fc", 400.0))  # current-loop bandwidth
    kp_i = (NOM["L1"] + NOM["L2"]) * wc
    ki_i = kp_i * wc / 10
    wv = 2 * math.pi * 20.0                      # DC-voltage-loop bandwidth
    kp_v = wv * NOM["Cdc"] * NOM["Vdc_ref"] / (1.5 * vm)
    ki_v = kp_v * wv / 5
    wn, zeta = 2 * math.pi * float(p.get("f_pll", 30.0)), 0.707  # PLL
    kp_pll = 2 * zeta * wn / vm
    ki_pll = wn * wn / vm
    return dict(kp_i=kp_i, ki_i=ki_i, kp_v=kp_v, ki_v=ki_v, kp_pll=kp_pll, ki_pll=ki_pll)


def lcl_matrices(p):
    """Continuous model per alpha/beta axis, x = [i1, vcap, i2],
    inputs u = [v_conv, v_grid]; discretized exactly for dt."""
    w = 2 * math.pi * p["f"]
    zg = p["vll"] ** 2 / (p["scr"] * p["s_rated"])
    rg = zg / math.sqrt(1 + p["xr"] ** 2)
    lg = rg * p["xr"] / w
    L1, R1, L2, R2, C, Rd = p["L1"], p["R1"], p["L2"] + lg, p["R2"] + rg, p["Cf"], p["Rd"]
    A = np.array([[-(R1 + Rd) / L1, -1 / L1, Rd / L1],
                  [1 / C, 0, -1 / C],
                  [Rd / L2, 1 / L2, -(R2 + Rd) / L2]])
    B = np.array([[1 / L1, 0], [0, 0], [0, -1 / L2]])
    n = 3
    M = np.zeros((n + 2, n + 2))
    M[:n, :n], M[:n, n:] = A, B
    Md = expm(M * p["dt"])
    return Md[:n, :n], Md[:n, n:], (lg, rg)


def simulate(p_cmd, t_end, over=None, events=None, decim=10):
    """p_cmd(t): DC-link power injected by the DC/DC stage (W, >0 = V2G).
    events(t) -> (voltage scale, frequency Hz) for disturbance tests."""
    p = dict(NOM)
    if over:
        p.update(over)
    g = gains(p)
    Ad, Bd, _ = lcl_matrices(p)
    a = [[float(Ad[i, j]) for j in range(3)] for i in range(3)]
    b = [[float(Bd[i, j]) for j in range(2)] for i in range(3)]
    vm = p["vll"] * math.sqrt(2 / 3)
    dt, Ts = p["dt"], 1.0 / p["fsw"]
    nsub = int(round(Ts / dt))
    L1n = NOM["L1"] + NOM["L2"]       # decoupling inductance (grid-side current control)
    c = 2.0 / 3.0
    s3 = math.sqrt(3) / 2

    # states
    xa = [0.0, 0.0, 0.0]; xb = [0.0, 0.0, 0.0]
    vdc = p["Vdc_ref"]; pin = 0.0
    th_g = 0.0                       # grid angle
    th = 0.0; w_est = 2 * math.pi * 50.0; int_pll = 0.0
    int_v = 0.0; int_d = 0.0; int_q = 0.0; vd_f = vm
    da = db = dc_ = 0.5              # duty cycles applied (one-sample delay)
    nxt = (0.5, 0.5, 0.5)
    w0 = 2 * math.pi * 50.0
    nsteps = int(round(t_end / dt))
    rec = {k: [] for k in ("t", "ia", "ib", "ic", "va", "vdc", "pg", "id", "iq", "pin", "vd", "vq", "mod")}
    vfd = vfq = 0.0; mod = 0.0
    # DC/DC stage: inductor current ib (> 0 discharge), PI current loop at 1 kHz bandwidth
    dcdc = p["dcdc"]; nb = int(round(1.0 / (p["fsw_b"] * dt))); ib = 0.0; int_b = 0.0
    kb = p["Lb"] * 2 * math.pi * 1000.0; kib = kb * 2 * math.pi * 100.0
    d_b = d_nxt = p["voc"] / p["Vdc_ref"]; vb = p["voc"]
    if dcdc:
        rec["ibat"] = []; rec["vbat"] = []
    carrier_period = nsub
    for k in range(nsteps):
        t = k * dt
        scale, fg = (1.0, p["f"]) if events is None else events(t)
        th_g += 2 * math.pi * fg * dt
        vga = scale * vm * math.cos(th_g)
        vgb = scale * vm * math.sin(th_g)
        # ---------- controller, sampled once per switching period ----------
        if k % nsub == 0:
            da, db, dc_ = nxt
            # measurements: filter voltage and converter current
            vfa = xa[1] + p["Rd"] * (xa[0] - xa[2])
            vfb = xb[1] + p["Rd"] * (xb[0] - xb[2])
            cs, sn = math.cos(th), math.sin(th)
            vfd = cs * vfa + sn * vfb
            vfq = -sn * vfa + cs * vfb
            # PLL
            int_pll += g["ki_pll"] * vfq * Ts
            w_est = w0 + g["kp_pll"] * vfq + int_pll
            th = (th + w_est * Ts) % (2 * math.pi)
            # DC-link loop -> d-axis current reference (positive = export)
            ev = p["Vdc_ref"] - vdc
            int_v += g["ki_v"] * ev * Ts
            vd_f += (vfd - vd_f) * Ts * 2 * math.pi * 10.0   # 10 Hz low-pass for the feedforward
            id_ff = pin / (1.5 * max(vd_f, 50.0)) if p.get("ff", True) else 0.0
            id_ref = id_ff - (g["kp_v"] * ev + int_v)
            id_ref = max(-p["i_lim"], min(p["i_lim"], id_ref))
            if p.get("id_fixed") is not None:
                id_ref = p["id_fixed"]
            iq_ref = 0.0
            i1d = cs * xa[2] + sn * xb[2]     # grid-side current feedback
            i1q = -sn * xa[2] + cs * xb[2]
            ed, eq = id_ref - i1d, iq_ref - i1q
            int_d += g["ki_i"] * ed * Ts
            int_q += g["ki_i"] * eq * Ts
            vcd = vfd + g["kp_i"] * ed + int_d - w_est * L1n * i1q
            vcq = vfq + g["kp_i"] * eq + int_q + w_est * L1n * i1d
            # inverse Park/Clarke, compensate one-sample delay in the angle
            thc = th + 1.5 * w_est * Ts
            cc, sc = math.cos(thc), math.sin(thc)
            va_ = cc * vcd - sc * vcq
            vb_ = sc * vcd + cc * vcq
            v_a = va_
            v_b = -0.5 * va_ + s3 * vb_
            v_c = -0.5 * va_ - s3 * vb_
            v0 = -0.5 * (max(v_a, v_b, v_c) + min(v_a, v_b, v_c))   # min-max zero-sequence injection
            v_a += v0; v_b += v0; v_c += v0
            half = max(vdc, 1.0) / 2
            mod = max(abs(v_a), abs(v_b), abs(v_c)) / half
            nxt = tuple(min(1.0, max(0.0, 0.5 + v / (2 * half))) for v in (v_a, v_b, v_c))
        # ---------- PWM: centre-aligned triangular carrier ----------
        ph = (k % carrier_period) / carrier_period
        tri = 2 * ph if ph < 0.5 else 2 - 2 * ph
        if p.get("averaged"):
            sa, sb, sc_ = da, db, dc_
        else:
            sa = 1.0 if da > tri else 0.0
            sb = 1.0 if db > tri else 0.0
            sc_ = 1.0 if dc_ > tri else 0.0
        pa, pb, pc = vdc * (sa - 0.5), vdc * (sb - 0.5), vdc * (sc_ - 0.5)
        vca = c * (pa - 0.5 * pb - 0.5 * pc)
        vcb = c * s3 * (pb - pc)
        # ---------- LCL plant, exact discretisation ----------
        xa = [a[i][0] * xa[0] + a[i][1] * xa[1] + a[i][2] * xa[2] + b[i][0] * vca + b[i][1] * vga for i in range(3)]
        xb = [a[i][0] * xb[0] + a[i][1] * xb[1] + a[i][2] * xb[2] + b[i][0] * vcb + b[i][1] * vgb for i in range(3)]
        # ---------- DC link ----------
        target = p_cmd(t)
        pin += (target - pin) * dt / p["tau_dc"]
        i1a = xa[0]
        i1b_ = -0.5 * xa[0] + s3 * xb[0]
        i1c = -0.5 * xa[0] - s3 * xb[0]
        idc_conv = sa * i1a + sb * i1b_ + sc_ * i1c
        if dcdc:
            vb = p["voc"] - p["rb"] * ib
            if k % nb == 0:
                d_b = d_nxt                              # one-period computation delay
                eb = pin / vb - ib                       # ib_ref from the commanded battery power
                int_b += kib * eb * nb * dt
                d_nxt = min(0.95, max(0.05, (vb - kb * eb - int_b) / max(vdc, 1.0)))
            ph_b = (k % nb) / nb
            s_b = 1.0 if d_b > (2 * ph_b if ph_b < 0.5 else 2 - 2 * ph_b) else 0.0
            ib += (vb - p["RLb"] * ib - s_b * vdc) * dt / p["Lb"]
            i_in = s_b * ib
        else:
            i_in = pin / max(vdc, 1.0)
        if not p.get("stiff_dc"):
            vdc += (i_in - idc_conv) * dt / p["Cdc"]
        if k % decim == 0:
            i2a = xa[2]
            i2b = -0.5 * xa[2] + s3 * xb[2]
            i2c = -0.5 * xa[2] - s3 * xb[2]
            rec["t"].append(t); rec["ia"].append(i2a); rec["ib"].append(i2b); rec["ic"].append(i2c)
            rec["va"].append(vga); rec["vdc"].append(vdc)
            rec["pg"].append(1.5 * (vga * xa[2] + vgb * xb[2]))
            cs, sn = math.cos(th), math.sin(th)
            rec["id"].append(cs * xa[2] + sn * xb[2]); rec["iq"].append(-sn * xa[2] + cs * xb[2])
            if dcdc:
                rec["ibat"].append(ib); rec["vbat"].append(vb)
            rec["pin"].append(pin); rec["vd"].append(vfd); rec["vq"].append(vfq); rec["mod"].append(mod)
    return {k: np.array(v) for k, v in rec.items()}, p


def thd(t, i, t0, t1, f0=50.0, hmax=50):
    sel = (t >= t0) & (t < t1)
    x, tt = i[sel], t[sel]
    n = len(x)
    fs = 1.0 / (tt[1] - tt[0])
    X = np.abs(np.fft.rfft(x * 1.0)) / n
    freqs = np.fft.rfftfreq(n, 1 / fs)
    def amp(h):
        return X[np.argmin(np.abs(freqs - h * f0))]
    a1 = amp(1)
    harm = np.sqrt(sum(amp(h) ** 2 for h in range(2, hmax + 1)))
    return 100.0 * harm / a1, a1


def pf(t, v, i, t0, t1, f0=50.0):
    sel = (t >= t0) & (t < t1)
    tt = t[sel]
    e = np.exp(-2j * np.pi * f0 * tt)
    V = np.sum(v[sel] * e); I = np.sum(i[sel] * e)
    return abs(np.cos(np.angle(V) - np.angle(I)))


SEQ = dict(g2v=(0.05, 0.25), standby=(0.25, 0.35), v2g=(0.35, 0.55), end=0.60)


def p_sequence(t):
    if SEQ["g2v"][0] <= t < SEQ["g2v"][1]:
        return -20e3
    if SEQ["v2g"][0] <= t < SEQ["v2g"][1]:
        return 20e3
    return 0.0


def cycle_avg(t, x, f0=50.0):
    n = int(round(1.0 / (f0 * (t[1] - t[0]))))
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def settle(t, pg, t_step, final, band=0.05, t_max=0.15):
    sel = (t >= t_step) & (t < t_step + t_max)
    tt, pp = t[sel], cycle_avg(t, pg)[sel]
    outside = np.flatnonzero(np.abs(pp - final) > band * abs(final))
    return float(tt[outside[-1]] - t_step) if len(outside) else 0.0


def metrics(r, label, P=20e3):
    t = r["t"]
    out = {}
    for mode, (t0, t1) in (("g2v", SEQ["g2v"]), ("v2g", SEQ["v2g"])):
        w0, w1 = t1 - 0.10, t1          # last 100 ms of the interval
        h, _ = thd(t, r["ia"], w0, w1)
        sel = (t >= w0) & (t < w1)
        p_mean = float(np.mean(r["pg"][sel]))
        pin_mean = float(np.mean(r["pin"][sel]))
        out[mode] = dict(thd=h, pf=pf(t, r["va"], r["ia"], w0, w1), p_grid=p_mean,
                         tracking_err=100 * abs(p_mean - pin_mean) / P,
                         settle_ms=1000 * settle(t, r["pg"], t0, p_mean))
    # DC-link deviation around the reversal (end of G2V to start of V2G + 100 ms)
    sel = (t >= SEQ["g2v"][0]) & (t < SEQ["end"])
    out["vdc_dev"] = float(np.max(np.abs(r["vdc"][sel] - NOM["Vdc_ref"])))
    out["vq_max"] = float(np.max(np.abs(r["vq"][t > 0.1])))
    stable = bool(np.all(np.isfinite(r["vdc"])) and out["vdc_dev"] < 80 and
                  np.max(np.abs(r["ia"][t > 0.05])) < 120)
    out["stable"] = stable
    out["label"] = label
    return out


def make_seq(P):
    def f(t):
        if SEQ["g2v"][0] <= t < SEQ["g2v"][1]:
            return -P
        if SEQ["v2g"][0] <= t < SEQ["v2g"][1]:
            return P
        return 0.0
    return f


CASES = [
    ("Nominal", 20e3, None, None),
    ("L, C -20%", 20e3, dict(L1=4e-3, L2=2.4e-3, Cf=1.2e-6), None),
    ("L, C +20%", 20e3, dict(L1=6e-3, L2=3.6e-3, Cf=1.8e-6), None),
    ("Weak grid SCR 2, 20 kW", 20e3, dict(scr=2.0), None),
    ("Weak grid SCR 2, 13 kW", 13e3, dict(scr=2.0), None),
    ("Weak grid SCR 2, 10 kW", 10e3, dict(scr=2.0), None),
    ("30% voltage sag (100 ms)", 20e3, None, lambda t: (0.7 if 0.42 <= t < 0.52 else 1.0, 50.0)),
    ("+0.5 Hz frequency step", 20e3, None, lambda t: (1.0, 50.5 if t >= 0.42 else 50.0)),
]


def run_case(i):
    label, P, over, ev = CASES[i]
    r, _ = simulate(make_seq(P), SEQ["end"], over=over, events=ev)
    m = metrics(r, label, P)
    if i == 0:
        np.savez(os.path.join(OUT, "converter_nominal_trace.npz"), **r)
    return m


def main():
    from multiprocessing import Pool
    with Pool(4) as pool:
        res = pool.map(run_case, range(len(CASES)))
    out = {m["label"]: m for m in res}
    for m in res:
        print(json.dumps(m, default=float))
    with open(os.path.join(OUT, "converter.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
