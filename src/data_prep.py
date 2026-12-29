"""Parse the downloaded CAISO day-ahead LMPs and Open-Meteo temperatures
into daily 24-hour arrays (local time, America/Los_Angeles).

Output: data/inputs_2025.npz with
  dates  (D,) ISO date strings
  price  (D, 24) $/kWh, hour-beginning local time
  temp   (D, 24) deg C
"""
import csv, glob, io, json, os, sys, zipfile
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_P = os.path.join(ROOT, "data", "raw_caiso")
RAW_W = os.path.join(ROOT, "data", "raw_weather")


def load_prices():
    vals = defaultdict(list)  # (date, hour0) -> [$/MWh]
    for zpath in sorted(glob.glob(os.path.join(RAW_P, "lmp_*.zip"))):
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                if not name.endswith(".csv"):
                    continue
                text = z.read(name).decode("utf-8")
                for row in csv.DictReader(io.StringIO(text)):
                    if row["LMP_TYPE"] != "LMP":
                        continue
                    hour0 = int(row["OPR_HR"]) - 1  # hour-ending -> hour-beginning
                    if hour0 > 23:  # 25th hour on the DST fall-back day
                        hour0 = 23
                    vals[(row["OPR_DT"], hour0)].append(float(row["MW"]))
    return vals


def load_temps():
    with open(os.path.join(RAW_W, "pasadena_2025.json"), encoding="utf-8") as f:
        js = json.load(f)
    vals = defaultdict(list)
    for t, v in zip(js["hourly"]["time"], js["hourly"]["temperature_2m"]):
        if v is None:
            continue
        vals[(t[:10], int(t[11:13]))].append(float(v))
    return vals


def main():
    pv, tv = load_prices(), load_temps()
    dates = sorted({d for d, _ in pv})
    price, temp, keep = [], [], []
    for d in dates:
        p = [np.mean(pv[(d, h)]) if (d, h) in pv else np.nan for h in range(24)]
        t = [np.mean(tv[(d, h)]) if (d, h) in tv else np.nan for h in range(24)]
        p, t = np.array(p), np.array(t)
        # spring-forward day misses one hour: fill from the neighbouring hour
        for arr in (p, t):
            for h in range(24):
                if np.isnan(arr[h]):
                    arr[h] = arr[h - 1] if h > 0 else arr[h + 1]
        if np.isnan(p).any() or np.isnan(t).any():
            continue
        price.append(p / 1000.0)  # $/MWh -> $/kWh
        temp.append(t)
        keep.append(d)
    price, temp = np.array(price), np.array(temp)
    out = os.path.join(ROOT, "data", "inputs_2025.npz")
    np.savez(out, dates=np.array(keep), price=price, temp=temp)
    print(f"{len(keep)} days, {keep[0]} .. {keep[-1]}")
    print(f"price $/kWh: mean {price.mean():.4f}, min {price.min():.4f}, max {price.max():.4f}")
    print("mean price by hour:", np.round(price.mean(0), 4))
    print(f"temp degC: min {temp.min():.1f}, max {temp.max():.1f}")


if __name__ == "__main__":
    main()
