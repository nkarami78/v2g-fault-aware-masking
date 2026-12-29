"""Turn the downloaded ACN-Data Caltech 2019 sessions into a session pool.

Each record keeps: month, weekday class, local arrival hour, parking
duration (h) and requested energy (kWh). Times are converted from GMT to
Pacific time with the 2019 US daylight-saving rule (10 Mar 10:00 UTC to
3 Nov 09:00 UTC). Output: data/acn_pool_2019.npz
"""
import json, os, sys
from datetime import datetime, timezone, timedelta
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FMT = "%a, %d %b %Y %H:%M:%S GMT"
DST_ON = datetime(2019, 3, 10, 10, tzinfo=timezone.utc)
DST_OFF = datetime(2019, 11, 3, 9, tzinfo=timezone.utc)


def local(ts):
    t = datetime.strptime(ts, FMT).replace(tzinfo=timezone.utc)
    off = -7 if DST_ON <= t < DST_OFF else -8
    return (t + timedelta(hours=off)).replace(tzinfo=None)


GRACE_H = 5 / 60     # the first decision waits up to 5 min for the driver's entry
SMAX = 4             # stored driver entries per session (later ones are dropped)


def parse(raw):
    rows, ent, stats = [], [], dict(total=len(raw), no_disconnect=0, too_short=0, too_long=0, no_energy=0)
    for x in raw:
        if not x.get("disconnectTime"):
            stats["no_disconnect"] += 1; continue
        a, b = local(x["connectionTime"]), local(x["disconnectTime"])
        dur = (b - a).total_seconds() / 3600
        if dur < 0.5:
            stats["too_short"] += 1; continue
        if dur > 24:
            stats["too_long"] += 1; continue
        # driver entries in the order they were made: (time known, stated stay), h after plug-in
        e_first, e_last, seq = None, None, []
        for ui in sorted(x.get("userInputs") or [], key=lambda u: local(u["modifiedAt"]) if u.get("modifiedAt") else a):
            if ui.get("kWhRequested"):
                e_first = e_first or ui["kWhRequested"]; e_last = ui["kWhRequested"]
            if ui.get("requestedDeparture"):
                sd = (local(ui["requestedDeparture"]) - a).total_seconds() / 3600
                known = (local(ui["modifiedAt"]) - a).total_seconds() / 3600 if ui.get("modifiedAt") else 0.0
                if 0.25 <= sd <= 24 and known < dur and (not seq or abs(seq[-1][1] - sd) > 1e-6):
                    seq.append((0.0 if known <= GRACE_H else known, sd))
        e = e_first if e_first else x.get("kWhDelivered")
        if not e or e <= 0:
            stats["no_energy"] += 1; continue
        # retrospective protocol of the first submission: last entry, or the actual stay
        retro = seq[-1][1] if seq else dur
        # entries made before the same decision instant: only the latest counts
        rows.append((a.month, int(a.weekday() >= 5), a.hour + a.minute / 60, dur, float(e),
                     float(x.get("kWhDelivered") or 0), int(bool(seq)), retro,
                     float(e_last if e_last else e)))
        seq = seq[:SMAX - 1] + seq[-1:] if len(seq) > SMAX else seq
        ent.append(seq + [(np.nan, np.nan)] * (SMAX - len(seq)))
    return np.array(rows), np.array(ent, float), stats


def main(path, tag="2019"):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    arr, ent, stats = parse(raw)
    first = ent[:, 0, 1]
    out = os.path.join(ROOT, "data", f"acn_pool_{tag}.npz")
    np.savez(out, month=arr[:, 0].astype(int), weekend=arr[:, 1].astype(int), arr_h=arr[:, 2],
             dur_h=arr[:, 3], e_req=arr[:, 4], e_del=arr[:, 5], has_req=arr[:, 6].astype(int),
             retro_h=arr[:, 7], known_h=ent[:, :, 0], stated_h=ent[:, :, 1])
    m = np.isfinite(first)
    err = arr[m, 3] - first[m]
    stats.update(kept=len(arr), arr_med=float(np.median(arr[:, 2])), dur_med=float(np.median(arr[:, 3])),
                 ereq_med=float(np.median(arr[:, 4])), weekend=float(arr[:, 1].mean()),
                 no_entry=float(1 - m.mean()), revised=float(np.isfinite(ent[:, 1, 1])[m].mean()),
                 late_entry=float((ent[m, 0, 0] > 0).mean()),
                 dep_err_med=float(np.median(err)), dep_early=float(np.mean(err < -0.5)),
                 dep_late=float(np.mean(err > 0.5)))
    print(stats)
    with open(os.path.join(ROOT, "results", f"acn_pool_stats{'' if tag == '2019' else '_' + tag}.json"), "w") as f:
        json.dump(stats, f)


if __name__ == "__main__":
    main(*sys.argv[1:])
