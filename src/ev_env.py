"""Averaged model of the 20 kW bidirectional charger and EV battery,
one charging session per episode, 15-minute supervisory steps.

Sign convention: grid power P_grid > 0 is export (V2G), < 0 is import (G2V);
battery current i > 0 is discharge.
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- parameters (all stated in the paper, Table 2) ----------------
DT_H = 0.25                 # supervisory step (h)
DT_S = DT_H * 3600.0
# Battery: Nissan LEAF e-plus 62 kWh pack (96s3p NMC), parameters measured by
# Marinelli et al., REST 2022, doi:10.1109/REST54687.2022.10023130 (Tables II, III, V)
Q_AH = 176.4                # nominal capacity (Ah)
E_NOM = 350.4 * Q_AH / 1000  # 61.8 kWh
OCV_SOC = np.array([6.7, 11.7, 16.5, 21.0, 25.6, 30.3, 35.0, 39.7, 44.4, 48.6, 53.0,
                    57.5, 61.7, 66.1, 70.5, 74.9, 79.1, 83.3, 87.3, 91.4, 94.5]) / 100
OCV_V = np.array([327.5, 334.2, 337.1, 341.5, 345.2, 347.1, 348.5, 349.8, 351.2, 352.9, 355.3,
                  358.6, 364.2, 368.5, 372.9, 377.3, 381.7, 386.3, 391.1, 396.0, 398.0])
# total resistance R0+R1+R2 at 24 degC (mOhm), SOC 16.5-94.5 %
RT_SOC = OCV_SOC[2:]
RT_MOHM = np.array([132.4, 137.1, 122.9, 119.1, 118.8, 122.1, 129.7, 141.9, 154.7, 153.0,
                    151.1, 122.8, 115.0, 118.8, 127.6, 138.6, 149.1, 159.0, 170.1])
R_T_COEF = 0.02             # 1/K; R(4 degC)/R(24 degC) = 1.35-1.72 measured
R_INT = 1.0                 # resistance multiplier (Scenario C varies it)
R_TH = 0.185                # K/W (measured)
C_TH = 16.3 * 3600 / R_TH   # J/K, from the measured 16.3 h cooling time constant
I_MAX = 65.0                # battery current limit (A)
SOC_MIN, SOC_MAX = 0.20, 0.95   # BMS stops charging at 96-97 % SOC
T_HARD, T_SOFT = 50.0, 40.0
SOC_TARGET = 0.80
LOSS = (0.10, 0.012, 0.0006)  # charger loss: a + b|P| + c P^2  (kW)

P_LEVELS = np.array([0, -5, -10, -15, -20, 5, 10, 15, 20], dtype=float)  # P_grid kW
N_ACT = len(P_LEVELS)
MODE = np.sign(P_LEVELS)      # 0 idle, -1 charge, +1 discharge
FULL_CHARGE = 4

# reward weights (selected by the sensitivity study, Section 7)
LAMBDA = dict(deg=0.02, T=0.01, sw=0.001, dep=0.50, viol=0.10)


def voc(soc):
    return np.interp(soc, OCV_SOC, OCV_V)


def r_pack(soc, temp, scale=1.0):
    """Pack resistance (ohm) from the measured table with a temperature factor."""
    f = np.clip(np.exp(R_T_COEF * (24.0 - temp)), 0.7, 2.5)
    return scale * f * np.interp(soc, RT_SOC, RT_MOHM) / 1000.0


def charger_loss(p_kw):
    a, b, c = LOSS
    p = abs(p_kw)
    return 0.0 if p == 0 else a + b * p + c * p * p


def battery_power(p_grid):
    """Battery terminal power (kW, discharge > 0) needed for a grid power."""
    if p_grid == 0:
        return 0.0
    return p_grid + charger_loss(p_grid) if p_grid > 0 else p_grid + charger_loss(p_grid)


def step_battery(soc, temp, t_amb, p_grid, r_int=R_INT, r_th=R_TH, q_ah=Q_AH):
    """Advance one 15-min step. Returns soc', temp', current (A), P_bat (kW)."""
    p_t = battery_power(p_grid) * 1000.0
    v = voc(soc)
    r = r_pack(soc, temp, r_int)
    disc = v * v - 4.0 * r * p_t
    i = (v - np.sqrt(max(disc, 0.0))) / (2.0 * r)
    soc2 = soc - i * DT_H / q_ah
    q = i * i * r
    tau = C_TH * r_th
    t_inf = t_amb + q * r_th
    temp2 = t_inf + (temp - t_inf) * np.exp(-DT_S / tau)
    return soc2, temp2, i, p_t / 1000.0


SOC_GRID = np.linspace(0.0, 1.0, 1001)
N_MAX = 160
EPS_DEP = 0.002      # margin on the departure target in the reachability test
T_REACH = 0.0        # pack temperature of the reachability table: a cold pack charges slowest
_REACH = {}


def reach_table(level=FULL_CHARGE):
    """REACH[j, n] = SOC reached from SOC_GRID[j] after n charging steps at the
    given action level (the strongest one the grid connection allows)."""
    if level not in _REACH:
        d = np.zeros(len(SOC_GRID))
        for j, x in enumerate(SOC_GRID):
            _, _, i, _ = step_battery(x, T_REACH, T_REACH, P_LEVELS[level])
            d[j] = -i * DT_H / Q_AH
        R = np.zeros((len(SOC_GRID), N_MAX + 1)); R[:, 0] = SOC_GRID
        for n in range(1, N_MAX + 1):       # compose the one-step map
            R[:, n] = np.interp(R[:, n - 1], SOC_GRID, SOC_GRID + d, right=2.0)
        _REACH[level] = np.minimum(R, 1.0)
    return _REACH[level]


def reach(soc, n, level=FULL_CHARGE):
    n = int(min(max(n, 0), N_MAX))
    return float(np.interp(soc, SOC_GRID, reach_table(level)[:, n]))


def cap_level(cap_chg):
    """Strongest charging action within a grid-side power cap (kW)."""
    ok = [a for a in range(N_ACT) if P_LEVELS[a] < 0 and -P_LEVELS[a] <= cap_chg + 1e-9]
    return max(ok, key=lambda a: -P_LEVELS[a]) if ok else 0


class Session:
    """One parking session. The vehicle actually leaves after n steps. `info`
    lists what the driver has stated: (step from which it is known, stated stay
    in steps). Until the driver states something, the site prior is used."""

    def __init__(self, price, price_exp, temp, arr_h, dur_h, soc0, info, weekend=0, group=""):
        # price/price_exp/temp are 48-h hourly arrays starting at 00:00 of the arrival day
        self.t0 = int(round(arr_h / DT_H))
        self.arr_h, self.weekend = arr_h, weekend
        self.n = max(2, int(round(dur_h / DT_H)))
        self.info = sorted(info)            # [(k_known, n_stated, from_driver)]
        self.t1 = self.t0 + self.n
        self.soc0 = soc0
        self._raw = (price, price_exp, temp)
        H = max([self.n] + [x[1] for x in self.info]) + 1
        self.price, self.price_exp, self.tamb = self.arrays(H)
        self.hour = ((self.t0 + np.arange(H)) * DT_H) % 24

    def known(self, k):
        """(stated stay in steps, stated by the driver?) as known at step k."""
        cur = self.info[0]
        for x in self.info:
            if x[0] <= k:
                cur = x
        return cur[1], cur[2]

    def arrays(self, H):
        """Import price, export credit and ambient temperature for the first H
        steps after arrival (day-ahead data, independent of the departure)."""
        price, pexp, temp = self._raw
        hours = np.minimum(((self.t0 + np.arange(H)) * DT_H).astype(int), len(price) - 1)
        return price[hours], pexp[hours], temp[hours]


SITE = os.environ.get("ACN_SITE", "2019")     # session pool used for the test sessions
_POOL = {}


def acn_pool(tag="2019"):
    """ACN-Data sessions prepared by acn_sessions.py (2019 = Caltech 2019)."""
    if tag not in _POOL:
        d = np.load(os.path.join(ROOT, "data", f"acn_pool_{tag}.npz"))
        _POOL[tag] = {k: d[k] for k in d.files}
    return _POOL[tag]


_PMF = {}


def stay_pmf(n_st, from_driver, arr_h, weekend, k_min=200, tag="2019"):
    """Distribution of the actual stay (steps) from the January-September
    sessions of the site: given the first stated stay if the driver stated one,
    otherwise given the arrival hour and weekday class."""
    key = (tag, n_st, True) if from_driver else (tag, round(arr_h * 2), weekend, False)
    if key not in _PMF:
        pool = acn_pool(tag)
        tr = pool["month"] <= 9
        if from_driver:
            m = tr & (pool["has_req"] > 0)
            x, du, x0 = pool["stated_h"][m, 0], pool["dur_h"][m], n_st * DT_H
            tol = max(0.5, 0.15 * x0)
        else:
            m = tr & (pool["weekend"] == weekend)
            x, du, x0, tol = pool["arr_h"][m], pool["dur_h"][m], round(arr_h * 2) / 2, 1.0
        d = np.abs(x - x0)
        sel = d <= tol
        if sel.sum() < k_min:
            sel = d <= np.sort(d)[min(k_min, len(d)) - 1]
        n = np.clip(np.round(du[sel] / DT_H).astype(int), 2, N_MAX)
        pmf = np.bincount(n, minlength=N_MAX + 1).astype(float)
        _PMF[key] = pmf / pmf.sum()
    return _PMF[key]


def prior_stay(arr_h, weekend, tag="2019"):
    """Point estimate used when the driver has stated nothing: median stay."""
    return int(np.searchsorted(np.cumsum(stay_pmf(0, False, arr_h, weekend, tag=tag)), 0.5))


def arrival_soc(e_req):
    """Arrival SOC such that the requested energy brings the pack to SOC*."""
    return float(np.clip(SOC_TARGET - e_req / E_NOM, SOC_MIN, SOC_TARGET - 0.01))


def make_sessions(data, day_idx, rng, soc0=None, info="causal", tag="2019", prior_tag=None, stay_scale=1.0):
    """One session per given 2025 day (day d needs day d+1 data). The parking
    session is drawn from the 2019 sessions of the same calendar month and
    weekday class, so training (Jan-Sep) and test (Oct-Dec) sessions come from
    disjoint parts of the 2019 data.

    info = "causal": every driver entry becomes known when it was made; before
    that, and if none is made, the site prior is used. "retro": the protocol of
    the first submission (last entry known at arrival; actual stay if none).
    "actual": the actual stay is known at arrival."""
    pool = acn_pool(tag)
    prior_tag = prior_tag or tag
    out = []
    for d in day_idx:
        date = str(data["dates"][d])
        month = int(date[5:7])
        import datetime as _dt
        wk = int(_dt.date.fromisoformat(date).weekday() >= 5)
        cand = np.flatnonzero((pool["month"] == month) & (pool["weekend"] == wk))
        if len(cand) == 0:
            cand = np.flatnonzero(pool["month"] == month)
        j = int(rng.choice(cand))
        price = np.concatenate([data["price"][d], data["price"][d + 1]])
        pexp = np.concatenate([data["price_exp"][d], data["price_exp"][d + 1]])
        temp = np.concatenate([data["temp"][d], data["temp"][d + 1]])
        s0 = arrival_soc(pool["e_req"][j]) if soc0 is None else soc0
        arr, dur = float(pool["arr_h"][j]), float(pool["dur_h"][j]) * stay_scale
        st = lambda h: max(1, int(round(h / DT_H)))
        if info == "actual":
            inf = [(0, max(2, st(dur)), True)]
        elif info == "retro":
            inf = [(0, st(float(pool["retro_h"][j])), True)]
        else:
            inf = {}
            for kn, sh in zip(pool["known_h"][j], pool["stated_h"][j]):
                if np.isfinite(sh):
                    inf[int(np.ceil(kn / DT_H - 1e-9))] = (st(sh), True)
            if 0 not in inf:
                inf[0] = (prior_stay(arr, wk, prior_tag), False)
            inf = [(k,) + v for k, v in inf.items()]
        out.append(Session(price, pexp, temp, arr, dur, s0, inf, wk))
    return out


PB_W = np.array([battery_power(p) for p in P_LEVELS]) * 1000.0
_DECAY = np.exp(-DT_S / (C_TH * R_TH))


class V2GEnv:
    """Plant and safety shield. The plant uses the true parameters (r_int, r_th,
    q_ah); the shield uses the nominal ones and the measured SOC, temperature
    and fault flag. sens = dict(soc_bias, soc_sd, t_bias, t_sd, delay) disturbs
    the measurements that the shield and the controllers receive;
    margin = dict(soc, t) tightens the shield. cap_chg / cap_dis (kW) are the
    converter limits for the grid strength at the connection point."""

    def __init__(self, price_mu, price_sd, lam=None, use_mask=True, r_int=R_INT, r_th=R_TH, q_ah=Q_AH,
                 obs_noise=None, obs_delay=0, sens=None, margin=None, cap_chg=20.0, cap_dis=20.0,
                 risk_obs=False, prior_tag="2019", rng=None):
        self.mu, self.sd = price_mu, price_sd
        self.lam = dict(LAMBDA if lam is None else lam)
        self.use_mask = use_mask
        self.r_int, self.r_th, self.q_ah = r_int, r_th, q_ah
        self.obs_noise, self.obs_delay = obs_noise, obs_delay
        self.sens = sens
        self.margin = margin or dict(soc=0.0, t=0.0)
        self.cap_chg, self.cap_dis = cap_chg, cap_dis
        self.lvl = cap_level(cap_chg)
        self.cap_ok = np.array([(-cap_chg - 1e-9 <= p <= cap_dis + 1e-9) for p in P_LEVELS])
        self.risk_obs, self.prior_tag = risk_obs, prior_tag
        self.rng = rng if rng is not None else np.random.default_rng(0)

    # ---------- episode ----------
    def reset(self, sess, fault_flag=None, t_init=None):
        self.s = sess
        self.k = 0
        self._mk, self._hot, self._mode = None, False, "normal"
        self.soc = sess.soc0
        self.temp = sess.tamb[0] if t_init is None else t_init
        self.p = 0.0
        self.prev_mode = 0
        self.fault = fault_flag
        self.guaranteed = True      # until the target is found unreachable
        self.reach0 = reach(sess.soc0, sess.known(0)[0], self.lvl) >= SOC_TARGET + EPS_DEP
        self.hist = []
        self.log = dict(cost=0.0, export=0.0, imp=0.0, throughput=0.0, switches=0, violations=0,
                        tmax=self.temp, obj=0.0, br_soc=0, br_t=0, br_i=0, br_soc_max=0.0,
                        t_masked=0, best_effort=0, steps=0)
        self._measure()
        o = self._obs_true()
        self.obs_buf = [o] * (self.obs_delay + 1)
        return self.obs()

    def _measure(self):
        """Update the measured SOC and temperature."""
        if self.k == 0:
            self._mbuf = []
        self._mbuf.append((self.soc, self.temp))
        if self.sens is None:
            self.soc_m, self.temp_m = self.soc, self.temp
            return
        z = self.sens
        soc, temp = self._mbuf[max(0, len(self._mbuf) - 1 - z.get("delay", 0))]
        self.soc_m = float(np.clip(soc + z.get("soc_bias", 0.0) + z.get("soc_sd", 0.0) * self.rng.normal(), 0, 1))
        self.temp_m = temp + z.get("t_bias", 0.0) + z.get("t_sd", 0.0) * self.rng.normal()

    def hazard_features(self):
        """What the departure-aware agents see: probability that the vehicle
        leaves within 15 min, 1 h, 2 h and 4 h, and its expected remaining stay."""
        n_st, drv = self.s.known(self.k)
        pmf = stay_pmf(n_st, drv, self.s.arr_h, self.s.weekend, tag=self.prior_tag)
        rest = pmf[self.k + 1:]
        tot = rest.sum()
        if tot <= 0:
            return [1.0, 1.0, 1.0, 1.0, 0.0]
        c = np.cumsum(rest) / tot
        q = [float(c[min(h, len(c)) - 1]) for h in (1, 4, 8, 16)]
        return q + [float((rest * np.arange(1, len(rest) + 1)).sum() / tot) * DT_H / 16.0]

    def _obs_true(self):
        s, k = self.s, self.k
        j = min(k, s.n - 1)
        h = s.hour[j]
        o = [self.p / 20.0, self.soc_m, (s.price[j] - self.mu) / self.sd,
             (s.price_exp[j] - self.mu) / self.sd, (self.temp_m - 25.0) / 10.0,
             max(s.known(k)[0] - k, 0) * DT_H / 16.0,
             np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)]
        if self.risk_obs:
            o += self.hazard_features()
        return np.array(o, dtype=np.float32)

    def obs(self):
        o = self.obs_buf[0].copy()
        if self.obs_noise is not None:
            o[1] += self.rng.normal(0, self.obs_noise["soc"])
            o[2] += self.rng.normal(0, self.obs_noise["price"] / self.sd)
            o[3] += self.rng.normal(0, self.obs_noise["price"] / self.sd)
            o[4] += self.rng.normal(0, self.obs_noise["temp"] / 10.0)
        return o

    # ---------- safety shield ----------
    def admissible(self):
        """Boolean mask over the 9 actions. Priorities: (1) fault -> idle only;
        (2) battery and converter limits, idle always kept; (3) departure
        target, which yields to (1) and (2)."""
        if self._mk == self.k:
            return self._mcache.copy()
        m = self._compute_mask()
        self._mk, self._mcache = self.k, m
        return m.copy()

    def _compute_mask(self):
        idle = np.zeros(N_ACT, dtype=bool); idle[0] = True
        if self.fault is not None and self.fault(self.k):
            self._mode = "fault"
            return idle
        s, k, mg = self.s, self.k, self.margin
        remaining = s.known(k)[0] - k
        # one-step prediction for all nine actions with the nominal model
        v, r = voc(self.soc_m), r_pack(self.soc_m, self.temp_m)
        i = (v - np.sqrt(np.maximum(v * v - 4.0 * r * PB_W, 0.0))) / (2.0 * r)
        soc2 = self.soc_m - i * DT_H / Q_AH
        t_inf = s.tamb[k] + i * i * r * R_TH
        t2 = t_inf + (self.temp_m - t_inf) * _DECAY
        ok_t = t2 < T_HARD - mg["t"]
        ok = (self.cap_ok & (np.abs(i) <= I_MAX)
              & ((soc2 >= SOC_MIN + mg["soc"] - 1e-9) | (P_LEVELS < 0))
              & ((soc2 <= SOC_MAX - mg["soc"] + 1e-9) | (P_LEVELS > 0)))
        hot = bool((ok & ~ok_t)[1:].any())
        hard = (ok & ok_t) | idle
        n = int(min(max(remaining - 1, 0), N_MAX))
        dep = np.interp(soc2, SOC_GRID, reach_table(self.lvl)[:, n]) >= SOC_TARGET + EPS_DEP + mg["soc"]
        self._hot = hot
        if (hard & dep).any():
            self._mode = "normal"
            return hard & dep
        self._mode = "best effort"      # target out of reach: keep every safe action except discharge
        return hard & (P_LEVELS <= 0)

    # ---------- dynamics ----------
    def step(self, a):
        s, k, lam = self.s, self.k, self.lam
        mask = self.admissible()
        lg = self.log
        if self._mode != "normal":
            # after the stated departure a missing target is not a broken promise
            # unless the driver has only now entered a departure that has already passed
            if k < s.known(k)[0] or (k > 0 and s.known(k) != s.known(k - 1) and self.soc < SOC_TARGET):
                self.guaranteed = False
            lg["best_effort"] += int(self._mode == "best effort")
        lg["t_masked"] += int(self._mode != "fault" and self._hot)
        lg["steps"] += 1
        executed = a
        r = 0.0
        if not mask[a]:
            lg["violations"] += 1
            r -= lam["viol"]
            executed = 0 if mask[0] else int(np.flatnonzero(mask)[0])
        p = P_LEVELS[executed]
        soc2, t2, i, p_bat = step_battery(self.soc, self.temp, s.tamb[k], p, self.r_int, self.r_th, self.q_ah)
        # breaches of the true limits by the executed command
        if p != 0:
            ex = max(SOC_MIN - soc2 if p > 0 else 0.0, soc2 - SOC_MAX if p < 0 else 0.0)
            lg["br_soc"] += int(ex > 1e-6); lg["br_soc_max"] = max(lg["br_soc_max"], ex)
            lg["br_t"] += int(t2 >= T_HARD); lg["br_i"] += int(abs(i) > I_MAX)
        c = s.price_exp[k] if p > 0 else s.price[k]
        r += c * p * DT_H
        r -= lam["deg"] * abs(p_bat) * DT_H
        r -= lam["T"] * max(0.0, t2 - T_SOFT) * DT_H
        mode = int(MODE[executed])
        if mode != self.prev_mode:
            r -= lam["sw"]
            lg["switches"] += 1
        lg["obj"] -= r + (lam["viol"] if not mask[a] else 0.0)
        lg["cost"] -= c * p * DT_H
        lg["export"] += max(p, 0) * DT_H
        lg["imp"] += max(-p, 0) * DT_H
        lg["throughput"] += abs(p_bat) * DT_H
        lg["tmax"] = max(lg["tmax"], t2)
        self.hist.append((k, executed, p, soc2, t2, c))
        self.soc, self.temp, self.p, self.prev_mode = soc2, t2, p, mode
        self.k += 1
        done = self.k >= s.n
        if done:
            short = max(0.0, SOC_TARGET - self.soc)
            r -= lam["dep"] * short * E_NOM
            lg["obj"] += lam["dep"] * short * E_NOM
            lg["short_kwh"] = short * E_NOM
            n_st, drv = s.known(k)
            lg["early"] = s.n < n_st
            lg["stated"], lg["reach0"] = bool(drv), bool(self.reach0)
            lg["guaranteed"] = bool(self.guaranteed and drv and not lg["early"])
            lg["dep_ok"] = (not lg["guaranteed"]) or short <= 1e-6
            lg["soc_end"] = self.soc
        self._measure()
        o = self._obs_true()
        self.obs_buf = self.obs_buf[1:] + [o]
        return self.obs(), r, done, executed


# ---------------- rule-based controllers ----------------
class Teacher:
    """Charge at full power below the 30th price percentile, discharge at full
    power above the 80th percentile, otherwise idle; then the shield."""

    def __init__(self, p_lo, p_hi):
        self.lo, self.hi = p_lo, p_hi

    def act(self, env):
        m = env.admissible()
        c = env.s.price[env.k]
        if c <= self.lo:
            pref = [4, 3, 2, 1, 0]
        elif c >= self.hi:
            pref = [8, 7, 6, 5, 0]
        else:
            pref = [0]
        for a in pref:
            if m[a]:
                return a
        ch = [a for a in (4, 3, 2, 1) if m[a]]      # the shield asks for charging
        return ch[0] if ch else int(np.flatnonzero(m)[0])


class Uncontrolled:
    """Charge at 20 kW from arrival until the departure target, then idle."""

    def act(self, env):
        m = env.admissible()
        if env.soc_m < SOC_TARGET:
            for a in (4, 3, 2, 1):
                if m[a]:
                    return a
        return 0 if m[0] else int(np.flatnonzero(m)[0])


# Retail tariff: PG&E Schedule EV2-A (bundled residential EV time-of-use rate),
# total energy rates effective 1 March 2026 (Advice 7846-E). Summer = June-September.
# Peak 16:00-21:00, partial peak 15:00-16:00 and 21:00-24:00, off-peak all other hours.
EV2A = {"summer": (0.53809, 0.42760, 0.22558), "winter": (0.41099, 0.39428, 0.22558)}
PEAK_HOURS = range(16, 21)
PART_HOURS = (15, 21, 22, 23)
EXPORT = os.environ.get("V2G_EXPORT", "retail")   # retail: export credited at EV2-A; lmp: at CAISO DAM LMP


def ev2a_day(month):
    pk, pp, op = EV2A["summer" if 6 <= month <= 9 else "winter"]
    c = np.full(24, op)
    c[list(PART_HOURS)] = pp
    c[list(PEAK_HOURS)] = pk
    return c


def load_data(kappa=1.0):
    """kappa scales the export credit relative to the retail import price."""
    d = np.load(os.path.join(ROOT, "data", "inputs_2025.npz"))
    out = {k: d[k] for k in d.files}
    out["lmp"] = out["price"] / 1.0
    months = np.array([int(x[5:7]) for x in out["dates"]])
    out["price"] = np.stack([ev2a_day(m) for m in months])
    out["price_exp"] = kappa * out["price"] if EXPORT == "retail" else out["lmp"].copy()
    return out


def split_days(data):
    dates = data["dates"]
    months = np.array([int(x[5:7]) for x in dates])
    idx = np.arange(len(dates) - 1)  # day d needs d+1
    train = idx[months[idx] <= 9]
    train = train[train + 1 < len(dates)]
    train = train[months[train + 1] <= 9]  # keep test prices unseen
    test = idx[months[idx] >= 10]
    return train, test
