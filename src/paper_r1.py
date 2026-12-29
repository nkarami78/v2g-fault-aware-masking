"""Tables, numbers and figures of the revised paper from results/r1 (written by
eval_r1.py, converter_r1.py, fdd_r1.py, scenario_f.py). Called by
make_paper_assets.py. Also writes results/r1/summary.json: aggregated values
only, without any session-level data."""
import json, os
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R1 = os.path.join(ROOT, "results", "r1")
RL = os.path.join(ROOT, "results", "rl_r1")
NAME = {"unc": "Uncontrolled", "rule": "Rule-based", "mpc": "MPC", "smpc": "Stochastic MPC", "dqn": "DQN", "ddqn": "DDQN",
        "risk": "Departure-aware DDQN", "imit": "DDQN + MPC imitation", "nomask": "DDQN, no mask",
        "lagr": "Lagrangian DDQN, no mask", "dp": "Perfect-foresight optimum", "umpc": "MPC, charging only",
        "usmpc": "Stochastic MPC, charging only", "udp": "Optimum, charging only"}
KEY = {"unc": "Unc", "rule": "Rule", "mpc": "MPC", "smpc": "SMPC", "dqn": "DQN", "ddqn": "DDQN", "risk": "Risk", "imit": "Imit",
       "nomask": "Nomask", "lagr": "Lagr", "dp": "DP", "umpc": "UMPC", "usmpc": "USMPC", "udp": "UDP"}


def load(b, *more):
    """Results of a block; further blocks with the same scenarios are merged in."""
    p = os.path.join(R1, b + ".json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    for x in more:
        for key, v in (load(x) or {}).items():
            d.setdefault(key, {}).update(v)
    return d


class Cell:
    """One scenario: {controller: list of seeds, each a dict of per-session arrays}."""

    def __init__(self, d):
        self.d, self.info = {}, None
        for c in d:
            self.info = self.info or d[c].get("info")
            k = c.split("#")[0]
            self.d.setdefault(k, []).append({a: np.array(v) for a, v in d[c].items() if a not in ("hist", "info")})

    def __contains__(self, k):
        return k in self.d

    def seeds(self, k, col="obj", sel=None):
        """seed means of a column"""
        return np.array([(r[col] if sel is None else r[col][sel]).astype(float).mean() for r in self.d[k]])

    def m(self, k, col="obj", sel=None):
        return float(self.seeds(k, col, sel).mean())

    def tot(self, k, col):
        return float(np.mean([r[col].sum() for r in self.d[k]]))

    def ps(self, k, col="obj"):
        """per-session values averaged over seeds"""
        return np.mean([r[col] for r in self.d[k]], axis=0)

    def eta(self, k, ref=("unc", "dp")):
        u, o = self.m(ref[0]), self.m(ref[1])
        return 100 * (u - self.seeds(k)) / (u - o)

    def classes(self):
        """Session classes that do not depend on the controller."""
        r = self.d["unc"][0]
        st, early, reach = r["stated"].astype(bool), r["early"].astype(bool), r["reach0"].astype(bool)
        # the driver replaced an entry by an earlier departure while the vehicle was parked
        rev = np.zeros(len(st), bool)
        for q, (inf, n) in enumerate(zip(self.info, r["n"])):
            e = [x[1] for x in sorted(inf) if x[2] and x[0] <= n]
            rev[q] = any(b < a for a, b in zip(e, e[1:]))
        ok = st & ~early
        return {"feasible": ok & reach & ~rev, "infeasible": ok & ~reach & ~rev, "revised": ok & rev, "early": st & early, "none": ~st}


def build(mac, money, pm, neg, tab, fig, plt, C, INK, INK2):
    S = {}

    def write(name, rows):
        with open(os.path.join(tab, name), "w") as f:
            f.write(neg("\n".join(rows)) + "\n")

    def sci(x):
        if x >= 1e-3:
            return f"{x:.3f}"
        m_, e = f"{x:.1e}".split("e")
        return f"${m_}\\times 10^{{{int(e)}}}$"

    # ------------------------------------------------------------ main
    B = Cell(load("main")["B"])
    order = ["unc", "rule", "mpc", "smpc", "dqn", "ddqn", "risk", "imit", "nomask", "lagr", "dp", "umpc", "usmpc", "udp"]
    rows = []
    for k in order:
        if k == "umpc":
            rows.append("\\midrule")
        f = lambda c, s="{:.2f}": pm(B.seeds(k, c), s)
        rows.append(f"{NAME[k]} & {f('obj')} & {f('cost')} & {f('export', '{:.1f}')} & {f('throughput', '{:.0f}')} & "
                    f"{f('short_kwh')} & {pm([r['violations'].sum() for r in B.d[k]], '{:.0f}')} & {pm(B.eta(k), '{:.1f}')} \\\\")
        t = KEY[k]
        mac("Obj" + t, money(B.m(k))); mac("Cost" + t, money(B.m(k, "cost"))); mac("Eta" + t, B.eta(k).mean())
        mac("Exp" + t, B.m(k, "export")); mac("Thr" + t, B.m(k, "throughput"), "{:.0f}")
        mac("Short" + t, B.m(k, "short_kwh"), "{:.2f}"); mac("Viol" + t, B.tot(k, "violations"), "{:.0f}")
        mac("Over" + t, 100 * B.tot(k, "violations") / B.tot(k, "steps"))
        mac("Tmax" + t, max(r["tmax"].max() for r in B.d[k]))
        S.setdefault("main", {})[NAME[k]] = dict(J=B.m(k), cost=B.m(k, "cost"), export=B.m(k, "export"),
                                                 throughput=B.m(k, "throughput"), short=B.m(k, "short_kwh"),
                                                 inadmissible=B.tot(k, "violations"), eta=float(B.eta(k).mean()))
    write("economic.tex", rows)
    mac("VtoGValue", money(B.m("udp") - B.m("dp"))); mac("VtoGValueSMPC", money(B.m("usmpc") - B.m("smpc")))
    pairs = [("smpc", "mpc"), ("smpc", "risk"), ("smpc", "imit"), ("smpc", "ddqn"), ("lagr", "mpc"), ("dqn", "mpc"), ("smpc", "usmpc"), ("dqn", "ddqn"), ("risk", "ddqn"), ("risk", "mpc"), ("ddqn", "mpc"),
             ("imit", "ddqn"), ("imit", "mpc"), ("ddqn", "unc"), ("risk", "unc"), ("mpc", "unc"), ("smpc", "unc")]
    for a, b in pairs:
        x, y = B.ps(a), B.ps(b); d = x - y
        p = wilcoxon(x, y).pvalue; nm = KEY[a] + "vs" + KEY[b]
        mac("Pval" + nm, sci(p)); mac("Win" + nm, 100 * np.mean(d < -1e-9), "{:.0f}"); mac("Lose" + nm, 100 * np.mean(d > 1e-9), "{:.0f}")
        S.setdefault("wilcoxon", {})[f"{a} vs {b}"] = dict(p=float(p), better=float(np.mean(d < -1e-9)), diff=float(d.mean()))
        print(f"{a:6s} vs {b:6s} dJ {d.mean():+.3f} p {p:.2e} better {100*np.mean(d<-1e-9):.0f}% worse {100*np.mean(d>1e-9):.0f}%")

    # ------------------------------------------------------------ energy above the target credited at the off-peak price
    OFF, TARGET, E_N = 0.226, 0.80, 61.8
    cr = {k: np.mean([r["obj"] - OFF * np.maximum(0, r["soc_end"] - TARGET) * E_N for r in B.d[k]], axis=0) for k in B.d}
    for k in B.d:
        e = 100 * (cr["unc"].mean() - cr[k].mean()) / (cr["unc"].mean() - cr["dp"].mean())
        mac("SurEta" + KEY[k], e); S.setdefault("surplus_credited", {})[NAME[k]] = dict(J=float(cr[k].mean()), eta=float(e))
    mac("SurBenefit", money(cr["unc"].mean() - cr["dp"].mean())); mac("Benefit", money(B.m("unc") - B.m("dp")))
    mac("SurPvalSMPCvsMPC", sci(wilcoxon(cr["smpc"], cr["mpc"]).pvalue)); mac("SurPvalRiskvsMPC", sci(wilcoxon(cr["risk"], cr["mpc"]).pvalue))
    mac("SurPvalImitvsMPC", sci(wilcoxon(cr["imit"], cr["mpc"]).pvalue)); mac("SurPvalDDQNvsMPC", sci(wilcoxon(cr["ddqn"], cr["mpc"]).pvalue))

    # ------------------------------------------------------------ departure classes
    cl = B.classes(); n = {k: int(v.sum()) for k, v in cl.items()}
    mac("NFeas", n["feasible"], "{:d}"); mac("NInfeas", n["infeasible"], "{:d}"); mac("NEarly", n["early"], "{:d}"); mac("NNone", n["none"], "{:d}"); mac("NRevd", n["revised"], "{:d}")
    print("departure classes", n)
    rows = []
    for k in ["unc", "rule", "mpc", "smpc", "ddqn", "risk", "imit", "nomask", "lagr", "dp"]:
        z = [NAME[k]]
        for c in ("feasible", "infeasible", "revised", "early", "none"):
            sat = np.mean([100 * np.mean(r["short_kwh"][cl[c]] <= 0.01 * E_N) for r in B.d[k]])    # within 1% SOC
            v = np.concatenate([r["short_kwh"][cl[c]] for r in B.d[k]])
            if c != "revised":
                z += [f"{sat:.0f}", f"{v.mean():.1f} / {np.percentile(v, 90):.1f}"]
            mac(f"Sat{c.title()}{KEY[k]}", sat, "{:.0f}"); mac(f"Sh{c.title()}{KEY[k]}", v.mean(), "{:.1f}")
            S.setdefault("departure", {}).setdefault(NAME[k], {})[c] = dict(n=n[c], satisfied=float(sat), mean=float(v.mean()),
                                                                          p90=float(np.percentile(v, 90)), max=float(v.max()))
        rows.append(" & ".join(z) + " \\\\")
    write("departure.tex", rows)
    # distribution of the shortfall where the target is not guaranteed
    fg, axs = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
    for ax, c, lab in ((axs[0], "early", "(a) left before the stated time"), (axs[1], "none", "(b) no departure stated")):
        for j, k in enumerate(("unc", "mpc", "smpc", "risk", "dp")):
            v = np.sort(np.concatenate([r["short_kwh"][cl[c]] for r in B.d[k]]))
            ax.step(np.r_[0, v], 100 * np.r_[0, np.arange(1, len(v) + 1)] / len(v), where="post", color=C[j],
                    ls=["-", "--", "-", "-.", ":"][j], label=NAME[k])
        ax.set_xlabel("Shortfall at departure (kWh)"); ax.set_title(f"{lab}, {n[c]} sessions", fontsize=8, loc="left"); ax.set_xlim(-0.3, None)
    axs[0].set_ylabel("Share of sessions (%)"); axs[0].legend(fontsize=6, loc="lower right"); axs[0].set_ylim(0, 102)
    fg.tight_layout(); fg.savefig(os.path.join(fig, "shortfall.pdf")); plt.close(fg)

    # ------------------------------------------------------------ information protocol
    I = load("info")
    if I:
        rows = []
        cells = {"causal": B, "retro": Cell(I["retro"]), "actual": Cell(I["actual"])}
        for k in ("unc", "rule", "mpc", "smpc", "ddqn", "risk", "imit", "dp"):
            rows.append(NAME[k] + "".join(f" & {pm(cells[c].seeds(k))} & {pm(cells[c].eta(k), '{:.1f}')}" for c in ("causal", "retro", "actual")) + " \\\\")
            for c in ("retro", "actual"):
                mac(f"{c.title()}Obj{KEY[k]}", money(cells[c].m(k))); mac(f"{c.title()}Eta{KEY[k]}", cells[c].eta(k).mean()); mac(f"{c.title()}Sh{KEY[k]}", cells[c].m(k, "short_kwh"), "{:.2f}")
                S.setdefault("information", {}).setdefault(c, {})[NAME[k]] = dict(J=cells[c].m(k), eta=float(cells[c].eta(k).mean()))
        write("info.tex", rows)

    # ------------------------------------------------------------ discount factor
    G = load("gamma")
    if G:
        rows = []
        for g in ("0.95", "0.98", "1.0"):
            c = B if g == "1.0" else Cell(G["g" + g])
            u, o = B.m("unc"), B.m("dp")
            z = [g.replace("1.0", "1 (main)")]
            for k in ("ddqn", "risk"):
                e = 100 * (u - c.seeds(k)) / (u - o)
                z += [pm(c.seeds(k)), pm(c.seeds(k, "short_kwh")), pm(e, "{:.1f}")]
                mac(f"Gam{KEY[k]}" + {"0.95": "Low", "0.98": "Mid", "1.0": "One"}[g], e.mean())
                S.setdefault("gamma", {}).setdefault(g, {})[NAME[k]] = dict(J=c.m(k), eta=float(e.mean()))
            rows.append(" & ".join(z) + " \\\\")
        write("gamma.tex", rows)

    # ------------------------------------------------------------ robustness overview
    rows, base = [], B
    def line(lab, c, key):
        z = [lab, f"{c.m('unc'):.2f}", f"{c.m('dp'):.2f}" if "dp" in c else "--"]
        for k in ("mpc", "smpc", "ddqn", "risk"):
            z.append("--" if k not in c else pm(c.eta(k), "{:.0f}") if "dp" in c else pm(c.seeds(k)))
            if k in c and "dp" in c:
                S.setdefault("robustness", {}).setdefault(key, {})[NAME[k]] = dict(J=c.m(k), eta=float(c.eta(k).mean()))
        masked = [k for k in c.d if k not in ("nomask", "lagr")]
        fails = sum(int((~r["dep_ok"].astype(bool)).sum()) for k in masked for r in c.d[k])
        br = [sum(int(r[q].sum()) for k in masked for r in c.d[k]) for q in ("br_soc", "br_t", "br_i")]
        z += [str(fails), "/".join(map(str, br))]
        S["robustness"][key]["guarantee_failures"] = fails; S["robustness"][key]["breaches_soc_t_i"] = br
        rows.append(" & ".join(z) + " \\\\")
        return fails, br
    line("B. Nominal", B, "nominal")
    for b, items in (("soc0", [("soc0.3", "A. Arrival SOC 30\\%"), ("soc0.5", "A. Arrival SOC 50\\%"), ("soc0.7", "A. Arrival SOC 70\\%")]),
                     ("param", [("p0.8", "C. $R$, $R_{th}$ $-$20\\%"), ("p1.2", "C. $R$, $R_{th}$ +20\\%"), ("q0.85", "C. Aged pack")]),
                     ("caps", [("scr3", "D. SCR 3 (20/15 kW)"), ("scr2", "D. SCR 2 (15/5 kW)"), ("scr1.5", "D. SCR 1.5 (10/0 kW)")]),
                     ("lmp", [("G", "G. Wholesale export price")]),
                     ("hot", [("hot", "H. Hot day"), ("hot30", "H. Hot day, arrival SOC 30\\%")]),
                     ("jpl", [("own", "I. JPL, own statistics"), ("caltech", "I. JPL, Caltech statistics")]),
                     ("shift", [("x0.7", "I. Stays $\\times$0.70"), ("x0.85", "I. Stays $\\times$0.85"), ("x1.15", "I. Stays $\\times$1.15")])):
        d = load(b, "lmprl") if b == "lmp" else load(b)
        for key, lab in items if d else []:
            c = Cell(d[key]); f_, br = line(lab, c, f"{b}:{key}")
            t = {"soc0.3": "SocThirty", "soc0.5": "SocFifty", "soc0.7": "SocSeventy", "p0.8": "ParLow", "p1.2": "ParHigh", "q0.85": "Aged",
                 "scr3": "ScrThree", "scr2": "ScrTwo", "scr1.5": "ScrOne", "G": "Whole", "hot": "Hot", "hot30": "HotThirty", "own": "JplOwn",
                 "caltech": "JplCal", "x0.7": "ShiftSev", "x0.85": "ShiftEig", "x1.15": "ShiftLong"}[key]
            for k in c.d:
                mac(f"{t}Obj{KEY[k]}", money(c.m(k))); mac(f"{t}Eta{KEY[k]}", c.eta(k).mean(), "{:.0f}")
                mac(f"{t}Exp{KEY[k]}", c.m(k, "export")); mac(f"{t}Sh{KEY[k]}", c.m(k, "short_kwh"))
                mac(f"{t}Tmax{KEY[k]}", max(r["tmax"].max() for r in c.d[k]))
                mac(f"{t}Tm{KEY[k]}", 100 * c.tot(k, "t_masked") / c.tot(k, "steps"), "{:.0f}")
    write("robustness.tex", rows)
    sess = {k: v for k, v in S["robustness"].items()}
    for nm, t in (("MPC", "MPC"), ("Stochastic MPC", "SMPC"), ("DDQN", "DDQN"), ("Departure-aware DDQN", "Risk")):
        e = [v[nm]["eta"] for v in sess.values() if nm in v]
        mac("RobMin" + t, min(e), "{:.0f}"); mac("RobMax" + t, max(e), "{:.0f}")
        print("robustness eta", nm, {k: round(v[nm]["eta"]) for k, v in S["robustness"].items() if nm in v})

    # ------------------------------------------------------------ sensor errors
    d = load("sensor")
    if d:
        rows = []
        lab = {"Noise": "Noise", "SOC bias +3%": "SOC bias +3\\%", "SOC bias -3%": "SOC bias $-$3\\%", "Temp. bias -3 K": "Temp. bias $-$3~K",
               "One-step delay": "One-step delay", "All (+3%)": "All, SOC +3\\%", "All (-3%)": "All, SOC $-$3\\%"}
        tot = {"0": 0, "1": 0}; big = {"0": 0.0, "1": 0.0}; tm = {"0": 0.0, "1": 0.0}
        for h in ("test", "hot"):
            for s_, l_ in lab.items():
                z = [("Test months" if h == "test" else "Hot day") if s_ == "Noise" else "", l_]
                for m_ in ("0", "1"):
                    c = Cell(d[f"{h}|{s_}|{m_}"])
                    a = lambda q: sum(int(r[q].sum()) for k in c.d for r in c.d[k]); st = a("steps")
                    bs, bt, bi = a("br_soc"), a("br_t"), a("br_i")
                    mx = max(r["br_soc_max"].max() for k in c.d for r in c.d[k]); tx = max(r["tmax"].max() for k in c.d for r in c.d[k])
                    miss = a("guaranteed") - sum(int((r["guaranteed"].astype(bool) & (r["short_kwh"] <= 1e-6)).sum()) for k in c.d for r in c.d[k])
                    wm = max([r["short_kwh"][r["guaranteed"].astype(bool)].max() for k in c.d for r in c.d[k] if r["guaranteed"].any()] or [0])
                    z += [f"{1000 * (bs + bi) / st:.1f}", f"{1000 * bt / st:.1f}", f"{100 * mx:.1f}", f"{100 * miss / max(a('guaranteed'), 1):.0f}", pm(c.seeds("smpc"))]
                    tot[m_] += bs + bt + bi; big[m_] = max(big[m_], 100 * mx); tm[m_] = max(tm[m_], tx)
                    S.setdefault("sensor", {})[f"{h}|{s_}|margin{m_}"] = dict(steps=st, soc=bs, temp=bt, current=bi, max_soc_excess=float(mx), tmax=float(tx),
                                                                       guaranteed=a("guaranteed"), missed=miss, worst_miss_kwh=float(wm), J_smpc=c.m("smpc"), J_mpc=c.m("mpc"))
                rows.append(" & ".join(z) + " \\\\")
            if h == "test":
                rows.append("\\midrule")
        write("sensor.tex", rows)
        for m_, t in (("0", "NoMargin"), ("1", "Margin")):
            mac("SensBr" + t, tot[m_], "{:.0f}"); mac("SensMax" + t, big[m_]); mac("SensT" + t, tm[m_])

    # ------------------------------------------------------------ temporary faults
    d = load("fault")
    if d:
        for key, t in (("f1", "One"), ("f2", "Two"), ("f4", "Four")):
            c = Cell(d[key])
            for k in c.d:
                mac(f"Rec{t}{KEY[k]}", money(c.m(k))); r = c.d[k]
                miss = np.mean([100 * np.mean((q["short_kwh"] > 1e-6)[cl["feasible"]]) for q in r])
                mac(f"RecMiss{t}{KEY[k]}", miss, "{:.0f}"); mac(f"RecSh{t}{KEY[k]}", c.m(k, "short_kwh"), "{:.2f}")
                S.setdefault("fault_recovery", {}).setdefault(key, {})[NAME[k]] = dict(J=c.m(k), feasible_missed=float(miss),
                    dep_fail=int(sum((~q["dep_ok"].astype(bool)).sum() for q in r)), short=c.m(k, "short_kwh"))

    # ------------------------------------------------------------ wear cost x export credit
    d = load("econ", "econrl")
    if d:
        D, K = ("0.0", "0.02", "0.04", "0.06", "0.08"), ("0.6", "0.7", "0.8", "0.9", "1.0")
        rows = []
        gain, lead = {}, []
        for x in D:
            ref = Cell(d[f"d{x}|k1.0"])
            z = [f"{float(x):.2f}"]
            for k_ in K:
                c = Cell(d[f"d{x}|k{k_}"])
                gs, gd = ref.m("usmpc") - c.m("smpc"), ref.m("udp") - c.m("dp")
                gain[x, k_] = gs, gd, c.m("smpc", "export"), c.m("dp", "export")
                z.append(f"{gs + 0.0 if abs(gs) >= 0.005 else 0.0:.2f} ({c.m('smpc', 'export'):.1f})")
                S.setdefault("econ", {})[f"deg{x}|export{k_}"] = dict(gain_smpc=gs, gain_dp=gd, export_smpc=c.m("smpc", "export"), export_dp=c.m("dp", "export"),
                    J_mpc=c.m("mpc"), J_smpc=c.m("smpc"), J_dp=c.m("dp"), J_unc=ref.m("unc"), J_risk=c.m("risk") if "risk" in c else None,
                    J_charging_only_smpc=ref.m("usmpc"), J_charging_only_dp=ref.m("udp"))
                x_, y_ = c.ps("smpc"), c.ps("mpc")
                lead.append((float((y_ - x_).mean()), float(wilcoxon(x_, y_).pvalue), 100 * (ref.m("unc") - c.m("smpc")) / (ref.m("unc") - c.m("dp")),
                             100 * (ref.m("unc") - c.m("mpc")) / (ref.m("unc") - c.m("dp"))))
            # smallest credit at which export is worth at least one cent per session (linear interpolation)
            for w, t in ((0, "SMPC"), (1, "DP")):
                g = [gain[x, k_][w] for k_ in K]; kk = [float(k_) for k_ in K]
                be = "$<$0.60" if g[0] >= 0.01 else "$>$1.00" if g[-1] < 0.01 else \
                    f"{np.interp(0.01, *zip(*[(g[i], kk[i]) for i in range(max(j for j in range(5) if g[j] < 0.01), 5)])):.2f}"
                if w == 0:
                    z.append(be)
                mac(f"Be{t}" + {"0.0": "Zero", "0.02": "Two", "0.04": "Four", "0.06": "Six", "0.08": "Eight"}[x], be)
            z.append(f"{ref.m('usmpc'):.2f}")
            rows.append(" & ".join(z) + " \\\\")
        write("econ.tex", rows)
        for i, t in enumerate(("LeadJ", "LeadP", "LeadEtaSMPC", "LeadEtaMPC")):
            v = [q[i] for q in lead]
            mac("Min" + t, sci(min(v)) if i == 1 else min(v), "{:.2f}" if i == 0 else "{:.0f}"); mac("Max" + t, sci(max(v)) if i == 1 else max(v), "{:.2f}" if i == 0 else "{:.0f}")
        rows = []
        for x in ("0.02", "0.04", "0.08"):
            for k_ in ("0.6", "0.8", "1.0"):
                c = Cell(d[f"d{x}|k{k_}"]); ref = Cell(d[f"d{x}|k1.0"])
                if "risk" not in c:
                    continue
                e = lambda k: 100 * (ref.m("unc") - c.seeds(k)) / (ref.m("unc") - c.m("dp"))
                rows.append(f"{x} & {k_} & {ref.m('unc'):.2f} & {c.m('dp'):.2f} & {e('mpc')[0]:.0f} & {e('smpc')[0]:.0f} & {pm(e('risk'), '{:.0f}')} & "
                            f"{c.m('mpc', 'export'):.1f} & {c.m('smpc', 'export'):.1f} & {pm(c.seeds('risk', 'export'), '{:.1f}')} \\\\")
        write("econ_ctl.tex", rows)

    # ------------------------------------------------------------ grid limits, classifier
    g = json.load(open(os.path.join(R1, "grid_map.json")))
    lim = {}
    for q in g:
        if q["xr"] == 10.0:
            lim.setdefault(q["scr"], {})[q["P"]] = q
    rows = []
    for scr in sorted(lim):
        z = [f"{scr:g}"]
        for P in (-20, -15, -10, -5, 5, 10, 15, 20):
            q = lim[scr].get(P)
            z.append("--" if q is None else f"{q['thd']:.1f}" if q["stable"] else "unst.")
        # highest power up to which every level is accepted
        cap = [0, 0]
        for w, sg in ((0, -1), (1, 1)):
            for P in (5, 10, 15, 20):
                if not lim[scr].get(sg * P, {}).get("accept"):
                    break
                cap[w] = P
        z.append(f"{cap[0]}/{cap[1]}")
        rows.append(" & ".join(z) + " \\\\")
    write("gridmap.tex", rows)
    f = json.load(open(os.path.join(R1, "fdd_shift.json")))
    ms = ["Hybrid, nominal training", "Hybrid, randomized training", "Random forest, nominal training", "Random forest, randomized training"]
    sets = ["Original test split", "Nominal", "SCR 50", "SCR 5", "SCR 2", "X/R 3", "Cable 200 m", "Load 15 kW", "PF 0.9 lag", "PF 0.9 lead", "Fault at bus B", "Randomized feeders (held out)"]
    write("shift.tex", [s_.replace("X/R 3", "$X/R$ 3") + "".join(f" & {f[m_][s_]['f1']:.1f}" for m_ in ms) + " \\\\" for s_ in sets])
    f = json.load(open(os.path.join(R1, "fdd_trip.json"))); rows = []
    models = list(dict.fromkeys(k.split("|")[0] for k in f)); feeds = list(dict.fromkeys(k.split("|")[1] for k in f if k.count("|") == 2))
    for fd in feeds:
        for k_ in "12345":
            z = [fd[0].upper() + fd[1:] if k_ == "1" else "", k_]
            for m_ in models:
                q = f.get(f"{m_}|{fd}|{k_}")
                z += ["--"] * 4 if q is None else [f"{q['det']:.1f}", f"{q['med']:.1f} / {q['p95']:.1f}", f"{q['ft_trans']:.0f}", f"{q['ft_normal']:.0f}"]
            rows.append(" & ".join(z) + " \\\\")
        rows.append("\\midrule")
    write("trip.tex", rows[:-1])
    t = json.load(open(os.path.join(R1, "fdd_timing.json")))
    for a, b in (("feat", "Feat"), ("infer", "Inf"), ("total", "Tot")):
        for i, q in enumerate(("Med", "NN", "Max")):
            mac(f"Time{b}{q}", t[a][i])

    # ------------------------------------------------------------ learning curves
    fg, axs = plt.subplots(1, 2, figsize=(6.8, 2.5))
    cur = lambda k: [json.load(open(os.path.join(RL, f"{k}_s{s}_deg0.02_g1.0_k1.0_curve.json")))["curve"] for s in range(5)]
    for j, k in enumerate(("dqn", "ddqn", "risk", "imit", "lagr")):
        y = np.array([[c["ret"] for c in r] for r in cur(k)]); x = np.arange(1, y.shape[1] + 1)
        axs[0].plot(x, y.mean(0), color=C[j], label=NAME[k].replace(", no mask", ""))
        axs[0].fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=C[j], alpha=0.15, lw=0)
        mac("Val" + KEY[k], money(y[:, -1].mean()))
    for k, col in (("lagr", C[4]), ("nomask", C[6])):
        iv = 100 * np.array([[c["interv"] for c in r] for r in cur(k)])
        axs[1].plot(np.arange(1, iv.shape[1] + 1), iv.mean(0), color=col, label=NAME[k].replace("Lagrangian DDQN, no mask", "Lagrangian DDQN"))
        mac({"lagr": "Lagr", "nomask": "Nomask"}[k] + "ValInterv", iv[:, -1].mean(), "{:.2f}")
    mac("LagrLam", np.mean([r[-1]["lam_viol"] for r in cur("lagr")]))
    axs[0].set_xlabel("Training pass"); axs[0].set_ylabel("Validation return per session (\\$)"); axs[0].legend(fontsize=6)
    axs[1].set_xlabel("Training pass"); axs[1].set_ylabel("Inadmissible requests (% of steps)")
    axs[1].set_yscale("log"); axs[1].set_ylim(1e-3, 1e3); axs[1].legend(fontsize=6, loc="lower right")
    axs[0].set_title("(a)", fontsize=8, loc="left"); axs[1].set_title("(b)", fontsize=8, loc="left")
    fg.tight_layout(); fg.savefig(os.path.join(fig, "learning.pdf")); plt.close(fg)
    with open(os.path.join(R1, "summary.json"), "w") as f:
        json.dump(S, f, indent=1)
    return S
