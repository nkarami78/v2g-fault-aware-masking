"""Revision studies on the switched converter model:
  map   admissible power against grid strength (used as the converter limit of the shield)
  full  complete battery-to-grid chain with the switched DC/DC stage
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import converter_sim as C

OUT = os.path.join(C.OUT, "r1"); os.makedirs(OUT, exist_ok=True)


def point(j):
    scr, xr, P = j
    r, _ = C.simulate(lambda t: P * 1e3 if t >= 0.05 else 0.0, 0.40, over=dict(scr=scr, xr=xr))
    t = r["t"]; w = t >= 0.30
    h, a1 = C.thd(t, r["ia"], 0.30, 0.40)
    dev = float(np.max(np.abs(r["vdc"][t > 0.05] - 800))); ipk = float(np.max(np.abs(r["ia"][t > 0.05])))
    ok = bool(np.isfinite(dev) and dev < 80 and ipk < 120)
    pg = float(np.mean(r["pg"][w]))
    return dict(scr=scr, xr=xr, P=P, thd=float(h), vdc_dev=dev, ipk=ipk, pg=pg, stable=ok,
                accept=bool(ok and h < 5 and abs(pg - P * 1e3) < 0.1 * abs(P) * 1e3))


def chain(j):
    lab, voc, rb, P = j
    r, _ = C.simulate(C.make_seq(P), C.SEQ["end"], over=dict(dcdc=True, voc=voc, rb=rb))
    m = C.metrics(r, lab, P); t = r["t"]
    for md, (a, b) in (("g2v", (0.15, 0.25)), ("v2g", (0.45, 0.55))):
        w = (t >= a) & (t < b); ib = r["ibat"][w]
        m[md].update(ib=float(ib.mean()), ripple=float(np.percentile(ib, 99.5) - np.percentile(ib, .5)),
                     p_bat=float((r["ibat"][w] * r["vbat"][w]).mean()))
    if lab == "mid":
        np.savez_compressed(os.path.join(OUT, "chain_trace.npz"), **{k: v[::2] for k, v in r.items()})
    return m


if __name__ == "__main__":
    np_ = int(os.environ.get("NPROC", 3))
    with Pool(np_) as pool:
        if "map" in sys.argv:
            J = [(s, 10.0, p) for s in (1.5, 2.0, 3.0, 5.0, 10.0, 20.0) for p in (-20, -15, -10, -5, 5, 10, 15, 20)]
            res = pool.map(point, J, chunksize=1)
            json.dump(res, open(os.path.join(OUT, "grid_map.json"), "w"))
            for x in res: print(x["scr"], x["P"], round(x["thd"], 2), round(x["vdc_dev"], 1), round(x["pg"]), x["accept"])
        if "full" in sys.argv:
            J = [("low", 337.1, 0.170, 20e3), ("mid", 355.3, 0.151, 20e3), ("high", 398.0, 0.170, 20e3), ("mid10", 355.3, 0.151, 10e3)]
            res = pool.map(chain, J, chunksize=1)
            json.dump(res, open(os.path.join(OUT, "chain.json"), "w"))
            for x in res: print(json.dumps(x))
