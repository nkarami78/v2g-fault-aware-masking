"""Download ACN-Data charging sessions for one site and year.

Run it yourself; the API token is read from the ACN_TOKEN environment
variable and is never written to disk:

    $env:ACN_TOKEN = "<your token>"
    python fetch_acn.py caltech 2019

Output: data/raw_acn/<site>_<year>.json (list of session records).
"""
import json, os, sys, time
from datetime import datetime, timezone
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "https://ev.caltech.edu/api/v1/"


def gmt(d):
    return d.strftime("%a, %d %b %Y %H:%M:%S GMT")


def main():
    token = os.environ.get("ACN_TOKEN")
    if not token:
        sys.exit("Set the ACN_TOKEN environment variable first.")
    site = sys.argv[1] if len(sys.argv) > 1 else "caltech"
    year = int(sys.argv[2]) if len(sys.argv) > 2 else 2019
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    where = f'connectionTime>="{gmt(start)}" and connectionTime<"{gmt(end)}"'
    url = BASE + f"sessions/{site}"
    params = {"where": where, "sort": "connectionTime", "max_results": 1000}
    items, page = [], 0
    while url:
        r = requests.get(url, params=params, auth=(token, ""), timeout=60)
        if r.status_code != 200:
            sys.exit(f"HTTP {r.status_code}: {r.text[:300]}")
        js = r.json()
        items += js.get("_items", [])
        page += 1
        print(f"page {page}: {len(items)} sessions", flush=True)
        nxt = js.get("_links", {}).get("next", {}).get("href")
        url, params = (BASE + nxt, None) if nxt else (None, None)
        time.sleep(0.5)
    keep = ["sessionID", "stationID", "connectionTime", "disconnectTime",
            "doneChargingTime", "kWhDelivered", "userInputs"]
    out = [{k: it.get(k) for k in keep} for it in items]
    os.makedirs(os.path.join(ROOT, "data", "raw_acn"), exist_ok=True)
    path = os.path.join(ROOT, "data", "raw_acn", f"{site}_{year}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"saved {len(out)} sessions to {path}")


if __name__ == "__main__":
    main()
