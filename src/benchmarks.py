"""Optimization-based supervisors: backward dynamic programming over a grid of
SOC x pack temperature x previous mode, with the same nonlinear battery and
thermal model, action set, shield rules and objective as the environment.

* Perfect-foresight optimum ("dp"): knows the actual departure and the true
  battery parameters; subject to the same shield.
* MPC ("mpc"): plans to the stated departure (site prior if none is stated).
* Stochastic MPC ("smpc"): plans over the distribution of the actual departure.
MPC and stochastic MPC use nominal parameters and measured states, and re-plan
whenever the driver enters or changes the departure time."""
import hashlib, os
import numpy as np
import ev_env as E

SG = np.linspace(E.SOC_MIN, E.SOC_MAX, 501)     # 0.15 % SOC resolution
TG = np.arange(-5.0, 57.0, 2.0)                 # pack temperature grid (degC)
SG_C = np.linspace(E.SOC_MIN, E.SOC_MAX, 151)   # coarse grids for the imitation teacher
TG_C = np.arange(-5.0, 57.0, 4.0)
MODES = E.MODE.astype(int)
PB_ACT = np.array([E.battery_power(p) for p in E.P_LEVELS]) * 1000.0  # W


class Grid:
    """Everything in the DP that does not depend on the time step."""

    def __init__(self, SG, TG, r_scale=1.0, r_th=E.R_TH, q_ah=E.Q_AH):
        self.SG, self.TG = SG, TG
        S, T = np.meshgrid(SG, TG, indexing="ij")
        S, T = S[:, :, None], T[:, :, None]
        v, r = E.voc(S), E.r_pack(S, T, r_scale)
        p = PB_ACT[None, None, :]
        self.i = np.where(p == 0, 0.0, (v - np.sqrt(np.maximum(v * v - 4 * r * p, 0.0))) / (2 * r))
        self.s2 = S - self.i * E.DT_H / q_ah
        e = np.exp(-E.DT_S / (E.C_TH * r_th))
        self.t2_0, self.t2_amb = T * e + self.i ** 2 * r * r_th * (1 - e), 1 - e
        self.pb = np.abs(np.broadcast_to(p, self.s2.shape)) / 1000.0
        lo = (self.s2 >= E.SOC_MIN - 1e-9) | (E.P_LEVELS < 0)
        hi = (self.s2 <= E.SOC_MAX + 1e-9) | (E.P_LEVELS > 0)
        self.ok = lo & hi & (np.abs(self.i) <= E.I_MAX)
        fs = np.clip((self.s2 - SG[0]) / (SG[1] - SG[0]), 0, len(SG) - 1.000001)
        self.i0 = fs.astype(int); self.ws = fs - self.i0
        self.m = np.broadcast_to(MODES + 1, self.s2.shape)
        self.short = np.maximum(0.0, E.SOC_TARGET - SG)
        self.short2 = np.maximum(0.0, E.SOC_TARGET - self.s2)
        self._reach = {}

    def reach(self, n, lvl):
        n = int(min(max(n, 0), E.N_MAX))
        if (n, lvl) not in self._reach:
            self._reach[n, lvl] = (np.interp(self.s2, E.SOC_GRID, E.reach_table(lvl)[:, n])
                                   >= E.SOC_TARGET + E.EPS_DEP)
        return self._reach[n, lvl]


_GRIDS = {}


def grid(coarse=False, r_scale=1.0, r_th=E.R_TH, q_ah=E.Q_AH):
    key = (coarse, r_scale, r_th, q_ah)
    if key not in _GRIDS:
        _GRIDS[key] = Grid(SG_C if coarse else SG, TG_C if coarse else TG, r_scale, r_th, q_ah)
    return _GRIDS[key]


def dp_policy(g, sess, k0, horizon, n_st, hazard, lam, cap_ok, lvl, v2g=True, fallback=None):
    """policy[k - k0, soc, temp, prev_mode+1] for steps k0..horizon-1. hazard[k]
    is the probability that the vehicle leaves right after step k given that it
    is still parked. n_st(k) is the stated stay that the shield uses at step k."""
    price, pexp, tamb = sess.arrays(horizon)
    nS, nT = len(g.SG), len(g.TG)
    pen = -lam["dep"] * E.E_NOM * g.short
    pen2 = -lam["dep"] * E.E_NOM * g.short2
    V = np.repeat(np.repeat(pen[:, None, None], nT, 1), 3, axis=2)
    pol = np.zeros((horizon - k0, nS, nT, 3), dtype=np.int8)
    allow = cap_ok & (E.P_LEVELS <= 0) if not v2g else cap_ok
    base = -lam["deg"] * g.pb * E.DT_H
    blocks = [slice(a, min(a + 2, nT)) for a in range(0, nT, 2)]    # small arrays stay in the CPU cache
    pos, neg0 = E.P_LEVELS > 0, E.P_LEVELS <= 0
    for k in range(horizon - 1, k0 - 1, -1):
        c = np.where(pos, pexp[k], price[k])
        gain = c * E.P_LEVELS * E.DT_H
        rch, h = g.reach(n_st(k) - k - 1, lvl), hazard[k]
        Vn = np.empty_like(V)
        for b in blocks:
            t2 = g.t2_0[:, b] + g.t2_amb * tamb[k]
            hard = g.ok[:, b] & allow & (t2 < E.T_HARD)
            hard[:, :, 0] = True
            both = hard & rch[:, b]
            ok = np.where(both.any(2, keepdims=True), both, hard & neg0)
            r = base[:, b] + gain - lam["T"] * E.DT_H * np.maximum(0.0, t2 - E.T_SOFT)
            vn = pen2[:, b]
            if h < 1.0:
                ft = np.clip((t2 - g.TG[0]) / (g.TG[1] - g.TG[0]), 0, nT - 1.000001)
                j0 = ft.astype(int); wt = ft - j0
                i0, m, ws = g.i0[:, b], g.m[:, b], g.ws[:, b]
                v0 = (1 - wt) * V[i0, j0, m] + wt * V[i0, j0 + 1, m]
                v1 = (1 - wt) * V[i0 + 1, j0, m] + wt * V[i0 + 1, j0 + 1, m]
                vn = h * vn + (1.0 - h) * ((1 - ws) * v0 + ws * v1)
            Q = np.where(ok, r + vn, -1e12)
            for pm in range(3):
                q = Q - lam["sw"] * (MODES != pm - 1)
                pol[k - k0, :, b, pm] = q.argmax(2)
                Vn[:, b, pm] = q.max(2)
        V = Vn
    return pol


CACHE = os.environ.get("DP_CACHE")      # optional folder for re-using identical plans


def cached_policy(g, gkey, sess, k0, horizon, n_st, hazard, lam, cap_ok, lvl, v2g):
    """dp_policy with a disk cache keyed by every input of the computation."""
    if not CACHE:
        return dp_policy(g, sess, k0, horizon, n_st, hazard, lam, cap_ok, lvl, v2g)
    h = hashlib.sha256(repr((gkey, k0, horizon, [n_st(k) for k in range(k0, horizon)], sorted(lam.items()),
                             lvl, v2g)).encode())
    for a in (*sess.arrays(horizon), np.asarray(hazard, float), np.asarray(cap_ok)):
        h.update(np.ascontiguousarray(a).tobytes())
    path = os.path.join(CACHE, h.hexdigest() + ".npz")
    if os.path.exists(path):
        try:
            return np.load(path)["pol"]
        except Exception:       # being written by another process
            pass
    pol = dp_policy(g, sess, k0, horizon, n_st, hazard, lam, cap_ok, lvl, v2g)
    tmp = path + f".{os.getpid()}.npz"
    try:
        np.savez_compressed(tmp, pol=pol); os.replace(tmp, path)
    except OSError:
        if os.path.exists(tmp):
            os.remove(tmp)
    return pol


def hazard_from_pmf(pmf, k0):
    """hazard[k] = P(N = k+1 | N >= k+1) for a vehicle still parked at step k0."""
    nz = np.flatnonzero(pmf[k0 + 1:])
    if len(nz) == 0:            # longer than any past session: assume it leaves now
        h = np.zeros(k0 + 1); h[k0] = 1.0
        return h
    H = k0 + 1 + int(nz[-1])
    surv = pmf[::-1].cumsum()[::-1]
    j = np.arange(1, H + 1)
    h = pmf[j] / np.maximum(surv[j], 1e-12)
    h[-1] = 1.0
    return h


class Planner:
    """Receding-horizon controller around dp_policy."""

    def __init__(self, kind, coarse=False, lam=None, v2g=True, prior_tag="2019"):
        self.kind, self.coarse, self.v2g, self.prior_tag = kind, coarse, v2g, prior_tag
        self.lam = lam
        self.sess = None

    def plan(self, env):
        s, k = env.s, env.k
        n_st, drv = s.known(k)
        if self.kind == "dp":
            gk = (self.coarse, env.r_int, env.r_th, env.q_ah)
            self.H = s.n
            hz = np.zeros(self.H); hz[-1] = 1.0
            sched = lambda j: s.known(j)[0]
        else:
            gk = (self.coarse, 1.0, E.R_TH, E.Q_AH)
            if self.kind == "mpc":
                self.H = max(n_st, k + 1) if k == 0 or n_st > k else k
                hz = np.zeros(max(self.H, 1)); hz[-1] = 1.0
            else:
                hz = hazard_from_pmf(E.stay_pmf(n_st, drv, s.arr_h, s.weekend, tag=self.prior_tag), k)
                self.H = len(hz)
            sched = lambda j: n_st
        g = grid(*gk)
        self.g, self.k0 = g, k
        lam = env.lam if self.lam is None else self.lam
        self.pol = (cached_policy(g, gk, s, k, self.H, sched, hz, lam, env.cap_ok, env.lvl, self.v2g)
                    if self.H > k else None)
        self.key = (n_st, drv)

    def act(self, env):
        if env.s is not self.sess or env.k == 0 and self.k0 != 0:
            self.sess = env.s
            self.plan(env)
        elif self.kind != "dp" and env.s.known(env.k) != self.key:
            self.plan(env)
        if self.pol is not None and env.k < self.H:
            G, T = self.g.SG, self.g.TG
            soc, temp = (env.soc, env.temp) if self.kind == "dp" else (env.soc_m, env.temp_m)
            js = int(np.clip(round((soc - G[0]) / (G[1] - G[0])), 0, len(G) - 1))
            jt = int(np.clip(round((temp - T[0]) / (T[1] - T[0])), 0, len(T) - 1))
            a = int(self.pol[env.k - self.k0, js, jt, env.prev_mode + 1])
        else:       # still parked after the planned horizon: charge to target, else idle
            a = env.lvl if env.soc_m < E.SOC_TARGET else 0
        m = env.admissible()
        if m[a]:
            return a
        if a == env.lvl or E.P_LEVELS[a] < 0:      # weaker charging if the strongest is blocked
            ch = [b for b in (4, 3, 2, 1) if m[b]]
            if ch:
                return ch[0]
        return 0 if m[0] else int(np.flatnonzero(m)[0])


class MPCTeacher(Planner):
    """MPC action for the current state, re-used as the imitation teacher."""

    def __init__(self, coarse=True):
        super().__init__("mpc", coarse)


def run_planner(env, sess, kind, lam=None, v2g=True, coarse=False, prior_tag="2019", **reset_kw):
    pl = Planner(kind, coarse, lam, v2g, prior_tag)
    env.reset(sess, **reset_kw)
    done = False
    while not done:
        _, _, done, _ = env.step(pl.act(env))
