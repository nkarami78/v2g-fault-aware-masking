"""Build every figure, table and number used in the manuscript from the
simulation outputs in simulation/results. Writes into journal_paper/."""
import json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PAPER = os.path.join(os.path.dirname(ROOT), "journal_paper")
FIG = os.path.join(PAPER, "figures"); TAB = os.path.join(PAPER, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

# reference categorical palette (fixed order) and text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.2, "savefig.bbox": "tight"})

M = {}   # macros
EXAMPLE = 96  # session shown in the example figure


def money(v, sign=False):
    pre = "$-$" if v < 0 else ("+" if sign else "")
    return pre + "\\$" + f"{abs(v):.2f}"


def neg(row):
    return re.sub(r"(?<![\w.$])-(\d)", r"$-$\1", row)


def mac(name, val, fmt="{:.1f}"):
    M[name] = fmt.format(val) if not isinstance(val, str) else val


def jload(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, fc="#f4f7fc", ec=INK2, fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, p, q, text=None, dy=0.02, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=INK2, lw=0.8, ls=ls))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center", va="bottom", fontsize=6, color=INK2)


def fig_framework():
    fig, ax = plt.subplots(figsize=(7.0, 3.5)); ax.set_axis_off(); ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1)
    fs = 6.3
    lab = dict(fontsize=6, color=INK2)
    box(ax, 0.00, 0.66, 0.17, 0.28, "Input data\nPG&E EV2-A tariff\nCAISO prices, ERA5\nACN-Data sessions", fs=fs)
    box(ax, 0.26, 0.66, 0.16, 0.28, "Supervisor\nmasked DQN/DDQN\nor stochastic MPC\n9 power levels", fc="#eaf2fc", fs=fs)
    box(ax, 0.51, 0.66, 0.16, 0.28, "Safety shield\n(action mask)\nSOC, current, T,\ndeparture, fault", fc="#fdf0e8", fs=fs)
    box(ax, 0.76, 0.66, 0.24, 0.28, "Averaged session model\n$\\Delta t$ = 15 min, losses,\nLEAF e+ OCV, $R(SOC,T)$,\nthermal model", fs=fs)
    box(ax, 0.00, 0.04, 0.19, 0.32, "Feeder model\nsource, cable, loads,\ncapacitor bank, faults\n$v_{abc}$, $i_{abc}$ at 10 kHz", fs=fs)
    box(ax, 0.29, 0.04, 0.19, 0.32, "Hybrid CNN-LSTM\nclassifier\n200-sample window\nevery 5 ms, $k$ = 2", fc="#f3effd", fs=fs)
    box(ax, 0.75, 0.04, 0.25, 0.32, "Switched converter model\n1 $\\mu$s step, 10 kHz PWM\nLCL + $R_d$, SRF-PLL,\n$V_{dc}$ loop, $i_2$ current loop", fc="#eef8f5", fs=fs)
    arrow(ax, (0.17, 0.80), (0.26, 0.80)); ax.text(0.215, 0.815, "state", ha="center", va="bottom", **lab)
    arrow(ax, (0.42, 0.80), (0.51, 0.80)); ax.text(0.465, 0.815, "request", ha="center", va="bottom", **lab)
    arrow(ax, (0.67, 0.80), (0.76, 0.80)); ax.text(0.715, 0.815, "action", ha="center", va="bottom", **lab)
    # feedback: next state and reward back to the supervisor
    ax.plot([0.86, 0.86, 0.34], [0.66, 0.53, 0.53], color=INK2, lw=0.8)
    arrow(ax, (0.34, 0.53), (0.34, 0.66))
    ax.text(0.745, 0.545, "next state, reward", ha="center", va="bottom", **lab)
    # fault path
    arrow(ax, (0.19, 0.20), (0.29, 0.20)); ax.text(0.24, 0.215, "windows", ha="center", va="bottom", **lab)
    ax.plot([0.48, 0.59], [0.20, 0.20], color=INK2, lw=0.8)
    arrow(ax, (0.59, 0.20), (0.59, 0.66))
    ax.text(0.535, 0.215, "fault flag", ha="center", va="bottom", **lab)
    # verification on the switched model
    arrow(ax, (0.95, 0.66), (0.95, 0.36), ls="--")
    ax.text(0.94, 0.445, "power levels\nverified", ha="right", va="center", **lab)
    fig.savefig(os.path.join(FIG, "framework.pdf")); plt.close(fig)


def fig_cnnlstm():
    fig, ax = plt.subplots(figsize=(7.0, 2.4)); ax.set_axis_off(); ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1)
    fs = 6.5
    box(ax, 0.00, 0.55, 0.10, 0.35, "Window\n200 x 6\n$v_{abc}$, $i_{abc}$", fs=fs)
    box(ax, 0.16, 0.55, 0.12, 0.35, "Conv1D 32, k7\nBN, ReLU\nMaxPool 2", fc="#eaf2fc", fs=fs)
    box(ax, 0.34, 0.55, 0.12, 0.35, "Conv1D 64, k5\nBN, ReLU\nMaxPool 2", fc="#eaf2fc", fs=fs)
    box(ax, 0.52, 0.55, 0.11, 0.35, "LSTM 64\n(50 steps)\nlast state", fc="#f3effd", fs=fs)
    box(ax, 0.12, 0.05, 0.30, 0.30, "44 statistical features:\nmean, s.d., RMS, peak, MAD,\nphase differences, correlations,\nzero sequence", fs=6.2)
    box(ax, 0.52, 0.05, 0.11, 0.30, "Dense 32\nReLU", fc="#fdf0e8", fs=fs)
    box(ax, 0.70, 0.30, 0.11, 0.40, "Concat 96\nDense 64\nDropout 0.2", fc="#eef8f5", fs=fs)
    box(ax, 0.87, 0.30, 0.13, 0.40, "Softmax 6\nNormal, L-G,\nL-L, L-L-G,\nL-L-L, transient", fs=fs)
    for p, q in (((0.10, 0.725), (0.16, 0.725)), ((0.28, 0.725), (0.34, 0.725)), ((0.46, 0.725), (0.52, 0.725)),
                 ((0.42, 0.20), (0.52, 0.20)), ((0.63, 0.725), (0.70, 0.62)), ((0.63, 0.20), (0.70, 0.38)),
                 ((0.81, 0.50), (0.87, 0.50))):
        arrow(ax, p, q)
    ax.plot([0.05, 0.05], [0.55, 0.20], color=INK2, lw=0.8)
    arrow(ax, (0.05, 0.20), (0.12, 0.20))
    fig.savefig(os.path.join(FIG, "cnn_lstm.pdf")); plt.close(fig)


# ---------------------------------------------------------------- converter
def converter():
    import converter_sim as CS
    res = jload("converter.json")
    nom = res["Nominal"]
    mac("ThdG", nom["g2v"]["thd"], "{:.2f}"); mac("ThdV", nom["v2g"]["thd"], "{:.2f}")
    mac("PfG", nom["g2v"]["pf"], "{:.3f}"); mac("PfV", nom["v2g"]["pf"], "{:.3f}")
    mac("SetG", nom["g2v"]["settle_ms"], "{:.0f}"); mac("SetV", nom["v2g"]["settle_ms"], "{:.0f}")
    mac("VdcDev", nom["vdc_dev"], "{:.1f}")
    mac("TrkG", nom["g2v"]["tracking_err"], "{:.1f}"); mac("TrkV", nom["v2g"]["tracking_err"], "{:.1f}")
    rows = []
    for lab, m in res.items():
        ok = "Yes" if m["stable"] and m["v2g"]["thd"] < 5 else "No"
        rows.append(f"{lab.replace('%', chr(92) + '%')} & {m['g2v']['thd']:.2f} & {m['v2g']['thd']:.2f} & {m['g2v']['pf']:.3f} & "
                    f"{m['v2g']['pf']:.3f} & {m['vdc_dev']:.1f} & {m['g2v']['settle_ms']:.0f} / {m['v2g']['settle_ms']:.0f} & {ok} \\\\")
    with open(os.path.join(TAB, "converter.tex"), "w") as f:
        f.write(neg("\n".join(rows)) + "\n")
    w = res["Weak grid SCR 2, 10 kW"]; mac("WeakThd", w["v2g"]["thd"], "{:.1f}")
    w13 = res["Weak grid SCR 2, 13 kW"]; mac("WeakThdThirteen", w13["v2g"]["thd"], "{:.1f}")
    sag = res["30% voltage sag (100 ms)"]; mac("SagDev", sag["vdc_dev"], "{:.0f}")
    # figure
    tr = np.load(os.path.join(RES, "converter_nominal_trace.npz"))
    t = tr["t"] * 1000
    fig, axs = plt.subplots(4, 1, figsize=(6.6, 5.6), sharex=True)
    for k, (key, lab) in enumerate((("ia", "$i_a$"), ("ib", "$i_b$"), ("ic", "$i_c$"))):
        axs[0].plot(t, tr[key], color=C[k], lw=0.6, label=lab)
    axs[0].set_ylabel("Grid current (A)"); axs[0].set_ylim(-48, 68)
    axs[0].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6.5)
    axs[1].plot(t, tr["vdc"], color=C[0]); axs[1].set_ylabel("$V_{dc}$ (V)")
    axs[2].plot(t, CS.cycle_avg(tr["t"], tr["pg"]) / 1000, color=C[0], label="grid, cycle average")
    axs[2].plot(t, tr["pin"] / 1000, color=C[1], ls="--", label="DC/DC command")
    axs[2].set_ylabel("Power (kW)"); axs[2].legend(loc="upper left")
    axs[3].plot(t, tr["id"], color=C[0], lw=0.8, label="$i_d$"); axs[3].plot(t, tr["iq"], color=C[1], lw=0.8, label="$i_q$")
    axs[3].set_ylabel("Current (A)"); axs[3].legend(ncol=2, loc="upper left"); axs[3].set_xlabel("Time (ms)")
    for a in axs:
        for x in (50, 250, 350, 550):
            a.axvline(x, color=INK2, lw=0.5, ls=":")
    for x_, s_ in ((150, "G2V, 20 kW"), (300, "standby"), (450, "V2G, 20 kW")):
        axs[0].text(x_, 64, s_, ha="center", va="top", fontsize=7, color=INK)
    fig.savefig(os.path.join(FIG, "converter_reversal.pdf")); plt.close(fig)


# ---------------------------------------------------------------- RL
def pm(vals, fmt="{:.2f}"):
    vals = np.asarray(vals, float)
    if len(vals) == 1 or np.ptp(vals) == 0:
        return fmt.format(vals[0])
    return fmt.format(vals.mean()) + " $\\pm$ " + fmt.format(vals.std(ddof=1))


def rl():
    import paper_r1
    paper_r1.build(mac, money, pm, neg, TAB, FIG, plt, C, INK, INK2)
    day()


def day():
    """Example session: long winter workplace stay; the driver left one hour before the stated time."""
    R = jload(os.path.join("r1", "main.json"))["B"]
    import ev_env as E
    q = EXAMPLE
    d = E.load_data(); _, te = E.split_days(d)
    s = E.make_sessions(d, np.repeat(te, 3), np.random.default_rng(2025))[q]
    fig, axs = plt.subplots(4, 1, figsize=(6.6, 5.6), sharex=True)
    for j, (k, lab) in enumerate((("rule", "Rule-based"), ("mpc", "MPC"), ("smpc", "Stochastic MPC"),
                                  ("risk#0", "Departure-aware DDQN"), ("dp", "Optimum"))):
        h = np.array(R[k]["hist"][q]); hrs = (s.t0 + h[:, 0]) * 0.25
        if j == 0:
            axs[0].step(hrs, h[:, 5], where="post", color=INK2)
        axs[1].step(hrs, h[:, 2], where="post", color=C[j], label=lab, lw=1.0 if j else 1.4)
        axs[2].plot(hrs + 0.25, h[:, 3] * 100, color=C[j])
        axs[3].plot(hrs + 0.25, h[:, 4], color=C[j])
    st_h = (s.t0 + s.known(s.n)[0]) * 0.25
    for ax in axs[1:]:
        ax.axvline(st_h, color=INK2, ls="--", lw=0.7)
    axs[2].text(st_h, 22, "stated departure ", fontsize=6, color=INK2, ha="right")
    axs[0].set_ylabel("Import price\n(\\$/kWh)"); axs[1].set_ylabel("Grid power (kW)\n+ export"); axs[2].set_ylabel("SOC (%)")
    axs[3].set_ylabel("Pack temp. (\u00b0C)")
    axs[2].axhline(80, color=INK2, ls=":", lw=0.7)
    h_, l_ = axs[1].get_legend_handles_labels()
    fig.legend(h_, l_, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.95), fontsize=6.5)
    axs[3].set_xlabel("Hour from midnight of the arrival day")
    fig.savefig(os.path.join(FIG, "day.pdf")); plt.close(fig)
    hm = lambda x: f"{int(x % 24):02d}:{int(round((x % 1) * 60)):02d}"
    mac("ExArr", hm(s.t0 * 0.25)); mac("ExDep", hm(s.t1 * 0.25)); mac("ExStated", hm(st_h))


def fdd():
    R = jload(os.path.join("fdd", "fdd_results.json"))
    names = ["RMS threshold", "Random forest", "SVM (RBF)", "CNN only", "LSTM only", "Hybrid CNN-LSTM (proposed)"]
    rows = []
    for n in names:
        r = R[n]
        g = lambda snr: [100 * x[snr]["f1"] for x in r]
        inf = np.mean([x["infer_ms"] for x in r])
        par = r[0].get("params", None)
        par = "--" if par is None else (f"{par/1000:.1f}k" if par > 999 else str(par))
        rows.append(f"{n.replace('Hybrid CNN-LSTM (proposed)', 'Hybrid CNN--LSTM (proposed)')} & {pm(g('None'), '{:.1f}')} & {pm(g('40'), '{:.1f}')} & "
                    f"{pm(g('30'), '{:.1f}')} & {pm(g('20'), '{:.1f}')} & {inf:.2f} & {par} \\\\")
    with open(os.path.join(TAB, "classifier.tex"), "w") as f:
        f.write(neg("\n".join(rows)) + "\n")
    hy = R["Hybrid CNN-LSTM (proposed)"]
    mac("FoneHyb", np.mean([100 * x["None"]["f1"] for x in hy]), "{:.1f}")
    mac("FoneHybTwenty", np.mean([100 * x["20"]["f1"] for x in hy]), "{:.1f}")
    for key, n in (("Cnn", "CNN only"), ("Lstm", "LSTM only"), ("Rf", "Random forest"), ("Svm", "SVM (RBF)"), ("Rms", "RMS threshold")):
        mac("Fone" + key, np.mean([100 * x["None"]["f1"] for x in R[n]]), "{:.1f}")
        mac("Fone" + key + "Twenty", np.mean([100 * x["20"]["f1"] for x in R[n]]), "{:.1f}")
    mac("InfHyb", np.mean([x["infer_ms"] for x in hy]), "{:.2f}")
    d = R["detection"]
    for key, n in (("Hyb", "Hybrid CNN-LSTM (proposed)"), ("Cnn", "CNN only"), ("Rms", "RMS threshold")):
        mac("Det" + key, 100 * d[n]["detected"], "{:.1f}"); mac("LatMed" + key, d[n]["median_ms"], "{:.0f}")
        mac("LatNinetyFive" + key, d[n]["p95_ms"], "{:.0f}"); mac("FalseTrip" + key, 100 * d[n]["false_trip_rate"], "{:.1f}")
    cl = jload(os.path.join("fdd", "fdd_results_cleantrain.json"))
    for key, n in (("Rf", "Random forest"), ("Hyb", "Hybrid CNN-LSTM (proposed)")):
        mac("Clean" + key, np.mean([100 * x["None"]["f1"] for x in cl[n]]), "{:.1f}")
        mac("Clean" + key + "Twenty", np.mean([100 * x["20"]["f1"] for x in cl[n]]), "{:.1f}")
    mac("InfRf", np.mean([x["infer_ms"] for x in R["Random forest"]]), "{:.0f}")
    mac("TypeAtTrip", 100 * d["Hybrid CNN-LSTM (proposed)"]["type_correct_at_trip"], "{:.1f}")
    rr = R["hybrid_acc_by_rf"]
    mac("AccRfFifty", 100 * rr["50.0"], "{:.1f}"); mac("AccRfTen", 100 * rr["10.0"], "{:.1f}"); mac("AccRfLow", 100 * min(rr["0.01"], rr["0.1"], rr["1.0"]), "{:.1f}")
    # confusion matrix figure (sequential, one hue)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe0f7", "#257de0", "#0d3f7a"])
    labels = ["Normal", "L-G", "L-L", "L-L-G", "L-L-L", "Transient"]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for ax, key, title in ((axs[0], "confusion_hybrid_clean", "(a) noise-free"), (axs[1], "confusion_hybrid_20dB", "(b) 20 dB SNR")):
        cm = np.array(R[key], float); cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1); ax.grid(False)
        for i in range(6):
            for j in range(6):
                if cm[i, j] > 0:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6.5, color="white" if cmn[i, j] > 0.55 else INK)
        ax.set_xticks(range(6)); ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticks(range(6)); ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted"); ax.set_title(title, fontsize=8, loc="left")
    axs[0].set_ylabel("True")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "confusion.pdf")); plt.close(fig)


def scenario_f():
    R = jload(os.path.join("r1", "scenario_f.json"))
    for key, nm in (("LG_1ohm", "LG"), ("LLG_0.1ohm", "LLG")):
        mac("Flat" + nm, R[key]["latency_ms"], "{:.1f}"); mac("Fdet" + nm, R[key]["detect_ms"], "{:.1f}"); mac("Fclass" + nm, R[key]["class_at_trip"])
    r = R["LG_1ohm"]
    t = (np.array(r["t"]) - r["t_inc"]) * 1000
    fig, axs = plt.subplots(3, 1, figsize=(6.6, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[2, 2, 1]))
    I = np.array(r["i_feeder"]); IC = np.array(r["i_charger"])
    for k in range(3):
        axs[0].plot(t, I[:, k], color=C[k], lw=0.8, label=f"phase {'abc'[k]}")
        axs[1].plot(t, IC[:, k], color=C[k], lw=0.8)
    axs[0].set_ylabel("Feeder current (A)"); axs[0].legend(ncol=3, loc="upper left")
    axs[1].set_ylabel("Charger current (A)")
    dec = np.array(r["decisions"]); td = (dec[:, 0] - r["t_inc"]) * 1000
    keep = td >= -5.0          # earlier windows still contain the simulation start-up
    dec, td = dec[keep], td[keep]
    axs[2].step(td, dec[:, 1], where="post", color=C[0])
    axs[2].set_yticks(range(6)); axs[2].set_yticklabels(["Normal", "L-G", "L-L", "L-L-G", "L-L-L", "Trans."], fontsize=6)
    axs[2].set_ylabel("Classifier"); axs[2].set_xlabel("Time from fault inception (ms)")
    for a in axs:
        a.axvline(0, color=INK2, ls=":", lw=0.7); a.axvline((r["t_block"] - r["t_inc"]) * 1000, color=C[7], ls="--", lw=0.8)
    axs[0].text((r["t_block"] - r["t_inc"]) * 1000 + 1.0, axs[0].get_ylim()[0] * 0.75, "PWM blocked,\nidle forced", fontsize=6.5, color=INK)
    axs[0].set_xlim(t[0], t[-1])
    fig.savefig(os.path.join(FIG, "closedloop.pdf")); plt.close(fig)


def counts():
    import ev_env as E
    d = E.load_data(); tr, te = E.split_days(d)
    mac("Ntrain", len(tr), "{:d}"); mac("NtestDays", len(te), "{:d}"); mac("Ntest", 3 * len(te), "{:d}")
    st = jload("acn_pool_stats.json")
    mac("AcnKept", f"{st['kept']:,}"); mac("AcnTotal", f"{st['total']:,}")
    mac("AcnDur", st["dur_med"], "{:.1f}"); mac("AcnEreq", st["ereq_med"], "{:.0f}")
    h = st["arr_med"]; mac("AcnArr", f"{int(h):02d}:{int(round((h % 1) * 60)):02d}")
    S = E.make_sessions(d, np.repeat(te, 3), np.random.default_rng(2025))
    n0 = [x.known(0)[0] for x in S]
    mac("Infeas", 100 * np.mean([E.reach(x.soc0, k) < E.SOC_TARGET + E.EPS_DEP for x, k in zip(S, n0)]), "{:.0f}")
    mac("EarlyTest", 100 * np.mean([x.n < x.known(x.n)[0] and x.known(x.n)[1] for x in S]), "{:.0f}")
    mac("NoEntry", 100 * st["no_entry"], "{:.0f}"); mac("Revised", 100 * st["revised"], "{:.0f}"); mac("DepMed", st["dep_err_med"], "{:.1f}")
    mac("DepEarly", 100 * st["dep_early"], "{:.0f}"); mac("DepLate", 100 * st["dep_late"], "{:.0f}")
    mac("SessMeanH", np.mean([x.n for x in S]) * 0.25, "{:.1f}")
    mac("SpanPeak", 100 * np.mean([x.t0 < 84 and x.t1 > 64 for x in S]), "{:.0f}")


def main():
    fig_framework(); fig_cnnlstm(); counts()
    for fn in (converter, rl, fdd, scenario_f):
        try:
            fn()
        except FileNotFoundError as e:
            print("skipped", fn.__name__, e)
    with open(os.path.join(PAPER, "results_macros.tex"), "w") as f:
        f.write("% Generated by simulation/src/make_paper_assets.py -- do not edit by hand.\n")
        for k, v in sorted(M.items()):
            f.write(f"\\newcommand{{\\r{k}}}{{{v}}}\n")
    print(len(M), "macros")


if __name__ == "__main__":
    main()
