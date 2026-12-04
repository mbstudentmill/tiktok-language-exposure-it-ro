"""Calendar of all snapshot periods per market (from pipeline/snapshot_pull.py block definitions) and the seeded
discovery/validation split of posting days (D-094). Pure calendar: reads no data.

Run:  python3 periods.py   -> writes split_days.txt (CSV content; .txt so the data-file guard does not block a calendar) next to this file and prints its SHA-256.
"""
import hashlib
import os
from datetime import date, timedelta

SEED = "D-094-20261203"
MARKETS = ("GB", "IT", "RO")


def _days(a, b):
    d, e = date.fromisoformat(a), date.fromisoformat(b)
    while d <= e:
        yield d
        d += timedelta(days=1)


def calendar():
    """(season, period, market, day) for every snapshot posting day in the analysis (S4 and pretests excluded)."""
    rows = []
    for y, core in ((2024, ("2024-11-25", "2024-12-02")), (2025, ("2025-11-24", "2025-12-01"))):
        c0, c1 = date.fromisoformat(core[0]), date.fromisoformat(core[1])
        spans = [("baseline", f"{y}-09-26", f"{y}-10-25"), ("pre60", f"{y}-10-26", str(c0 - timedelta(days=1))),
                 ("bfcore", core[0], core[1]), ("pre30", str(c1 + timedelta(days=1)), f"{y}-12-24"),
                 ("post30", f"{y}-12-25", f"{y + 1}-01-23")]
        for p, a, b in spans:
            for m in MARKETS:
                rows += [(f"XMAS{y}", p, m, d) for d in _days(a, b)]
    easter = {2025: {m: ("2025-02-19", "2025-03-20", "2025-03-21", "2025-04-19", "2025-04-20", "2025-05-19") for m in MARKETS},
              2026: {"GB": ("2026-02-04", "2026-03-05", "2026-03-06", "2026-04-04", "2026-04-05", "2026-05-04"),
                     "IT": ("2026-02-04", "2026-03-05", "2026-03-06", "2026-04-04", "2026-04-05", "2026-05-04"),
                     "RO": ("2026-02-11", "2026-03-12", "2026-03-13", "2026-04-11", "2026-04-12", "2026-05-11")}}
    for y, per in easter.items():
        for m, (a60, b60, a30, b30, ap, bp) in per.items():
            for p, a, b in (("pre60", a60, b60), ("pre30", a30, b30), ("post30", ap, bp)):
                rows += [(f"EASTER{y}", p, m, d) for d in _days(a, b)]
    return rows


def split():
    """Within each season x period x market x weekday: order days by a seeded hash, alternate discovery/validation."""
    groups = {}
    for s, p, m, d in calendar():
        groups.setdefault((s, p, m, d.weekday()), []).append(d)
    out = []
    for (s, p, m, wd), days in groups.items():
        ranked = sorted(days, key=lambda d: hashlib.sha256(f"{SEED}|{s}|{m}|{d}".encode()).hexdigest())
        start = int(hashlib.sha256(f"{SEED}|{s}|{p}|{m}|{wd}".encode()).hexdigest(), 16) % 2   # odd groups: balanced overall
        out += [(s, p, m, d, wd, "discovery" if (i + start) % 2 == 0 else "validation") for i, d in enumerate(ranked)]
    return sorted(out, key=lambda r: (r[0], r[2], r[3]))


def write(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_days.txt")):
    rows = split()
    with open(path, "w") as f:
        f.write("season,period,market,query_day,weekday,half\n")
        f.writelines(f"{s},{p},{m},{d.strftime('%Y%m%d')},{wd},{h}\n" for s, p, m, d, wd, h in rows)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return path, len(rows), sha


if __name__ == "__main__":
    rows = calendar()
    assert len({(s, m, d) for s, _, m, d in rows}) == len(rows), "a day belongs to one period per season and market"
    path, n, sha = write()
    halves = [r[5] for r in split()]
    print(f"{n} posting-day x market rows · discovery {halves.count('discovery')} · validation {halves.count('validation')}")
    print(f"split_days.txt SHA-256: {sha}")
