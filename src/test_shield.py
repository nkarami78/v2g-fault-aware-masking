"""Property tests of the safety shield on random states and random actions."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ev_env as E
from train_rl import common


def scalar_mask(env):
    """Reference implementation, one action at a time."""
    s, k = env.s, env.k
    hard, dep = np.zeros(E.N_ACT, bool), np.zeros(E.N_ACT, bool)
    for a, p in enumerate(E.P_LEVELS):
        s2, t2, i, _ = E.step_battery(env.soc_m, env.temp_m, s.tamb[k], p)
        hard[a] = a == 0 or (env.cap_ok[a] and t2 < E.T_HARD and abs(i) <= E.I_MAX
                             and (s2 >= E.SOC_MIN - 1e-9 or p < 0) and (s2 <= E.SOC_MAX + 1e-9 or p > 0))
        dep[a] = E.reach(s2, s.known(k)[0] - k - 1, env.lvl) >= E.SOC_TARGET + E.EPS_DEP
    return hard & dep if (hard & dep).any() else hard & (E.P_LEVELS <= 0)


def main():
    data, train, test, mu, sd, lo, hi = common()
    rng = np.random.default_rng(0)
    ss = E.make_sessions(data, rng.choice(np.concatenate([train, test]), 1500), rng)
    n = g = f = b = 0
    for q, s in enumerate(ss):
        cap = [20, 10, 15][q % 3]
        env = E.V2GEnv(mu, sd, cap_chg=cap, cap_dis=[20, 5, 10][q % 3])
        fs = int(rng.integers(0, s.n)); fl = int(rng.integers(1, 5))
        flag = (lambda k: fs <= k < fs + fl) if q % 2 else None
        env.reset(s, fault_flag=flag, t_init=rng.uniform(10, 51))
        s.tamb = s.tamb + rng.choice([0, 25])
        done, was_reach, last = False, None, None
        while not done:
            m = env.admissible(); n += 1
            assert m.any()                                              # never empty
            if flag and flag(env.k):
                assert m.sum() == 1 and m[0]; f += 1                    # fault: idle only
            else:
                assert (m == scalar_mask(env)).all()
                b += env._mode == "best effort"
                # recursive feasibility: once reachable, stays reachable unless a fault,
                # a new departure or the temperature limit intervenes
                if last == ("normal", s.known(env.k)[0], False) and not env._hot:
                    assert env._mode == "normal", (env.soc, env.k, s.known(env.k))
            last = (env._mode, s.known(env.k)[0], env._hot)
            _, _, done, _ = env.step(int(rng.choice(np.flatnonzero(m))))
        L = env.log
        assert L["br_soc"] == L["br_t"] == L["br_i"] == 0 and L["violations"] == 0
        assert L["dep_ok"]; g += L["guaranteed"]
    print(f"ok: {len(ss)} sessions, {n} masks, {f} fault steps, {b} best-effort steps, {g} guaranteed targets met")


if __name__ == "__main__":
    main()
