"""Made-up PATSTAT and ORBIS extracts shaped as the paper describes them, with a truth file. Never data of the paper.

  python test/make_fake.py <paper pdf> <out folder> [--firms N] [--seed S] [--clean]

PATSTAT tables tls201, tls202, tls203 (real column names); ORBIS patent link by (appln_auth, appln_nr); ORBIS firms and
financials with blanks, gaps, zeros and outliers. Families have 1 to 3 members at different offices; some application
numbers repeat across offices; some families have two owners; some members are not in English; keywords sit in the title
or only in the abstract, in mixed case or with hyphens. Financials follow equation (2) of the paper with planted values,
and shocks to employment and capital that move with the productivity shock (so that instruments matter).
--clean: no outliers, blanks or zeros (for the estimator test).
truth.csv (written beside the inputs, in a folder truth/): AI and non-AI family counts per firm-year as built here.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from keywords import read_keywords  # noqa: E402

TRUE = {"theta1": 0.5, "dl": -0.47, "dc": 0.09, "ai": 0.03, "nonai": 0.02, "size": 0.0}
OFFICES = ["EP", "US", "JP", "CN", "KR", "DE"]
WORDS = "valve gear polymer battery housing fastener bearing coating sensor bracket pump seal alloy circuit hinge lens".split()
COUNTRIES = (["JP", "KR", "CN", "DE", "GB", "FR", "US"], [0.35, 0.15, 0.15, 0.1, 0.08, 0.07, 0.1])
NACE = ["26", "27", "28", "29", "61", "62", "72"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf"); ap.add_argument("out")
    ap.add_argument("--firms", type=int, default=1200); ap.add_argument("--seed", type=int, default=472)
    ap.add_argument("--clean", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    kws = read_keywords(a.pdf)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "..", "truth"), exist_ok=True)
    N = a.firms
    ids = ["%s%09d" % (c, i) for i, c in enumerate(rng.choice(COUNTRIES[0], N, p=COUNTRIES[1]))]
    firms = pd.DataFrame({"bvd_id": ids, "country_iso": [x[:2] for x in ids], "nace2": rng.choice(NACE, N)})
    years = np.arange(1998, 2017)
    lam_ai = rng.gamma(0.6, 0.8, N)
    lam_n = rng.gamma(2.0, 1.0, N)
    no_ai_window = rng.random(N) < 0.08          # AI only before 2000: not a firm of the sample

    # ---- patents
    fam_rows, app_rows, tit_rows, abs_rows, link_rows, truth = [], [], [], [], [], {}
    appln_id, fam_id = 10_000_000, 500_000_000
    used_nr, seen = [], set()

    def add_family(owners, year, is_ai):
        nonlocal appln_id, fam_id
        fam_id += 1
        m = rng.integers(1, 4)
        offices = rng.choice(OFFICES, m, replace=False)
        en_member = rng.integers(0, m)
        kw = rng.choice(kws)
        where = rng.choice(["title", "abstract"])
        mem = []
        for k in range(m):
            appln_id += 1
            if used_nr and rng.random() < 0.05:
                nr = used_nr[rng.integers(len(used_nr))]       # same number at another office: a trap for a link on numbers alone
            else:
                nr = "%08d" % rng.integers(0, 10**8)
            while (offices[k], nr) in seen:
                nr = "%08d" % rng.integers(0, 10**8)
            seen.add((offices[k], nr))
            used_nr.append(nr)
            fy = year + (0 if k == 0 else int(rng.integers(0, 3)))
            app_rows.append((appln_id, offices[k], nr, fy, year, fam_id))
            lg = "en" if k == en_member else rng.choice(["ja", "de", "zh"])
            base = " ".join(rng.choice(WORDS, 4))
            t, ab = "Improved " + base, "A device with " + base + " is disclosed."
            if is_ai and k == en_member:
                kw2 = kw.upper() if rng.random() < 0.3 else kw.replace(" ", "-") if rng.random() < 0.3 else kw
                if where == "title":
                    t = t + " using " + kw2
                else:
                    ab = ab + " It applies " + kw2 + " to the data."
            if (not is_ai) and lg != "en" and rng.random() < 0.3:
                ab = ab + " " + kw                               # keyword in a non-English record: not AI under the switch
            tit_rows.append((appln_id, lg, t))
            if rng.random() < 0.95 or (is_ai and k == en_member and where == "abstract"):
                abs_rows.append((appln_id, lg, ab))                  # some abstracts absent, never the one that makes a family AI
            mem.append((offices[k], nr))
        linked = [mem[i] for i in sorted(set(rng.integers(0, m, size=rng.integers(1, m + 1))))]
        for o in owners:
            for off, nr in linked:
                link_rows.append((o, off, nr))
            key = (o, year)
            c = truth.setdefault(key, [0, 0])
            c[1 if is_ai else 0] += 1

    for i in range(N):
        za = zn = 0.0
        for y in years:
            za = 0.8 * za + rng.normal(0, 0.5)                   # persistent patenting intensity
            zn = 0.8 * zn + rng.normal(0, 0.5)
            n_ai = 0 if (no_ai_window[i] and y >= 2000) else rng.poisson(lam_ai[i] * np.exp(za))
            if no_ai_window[i] and y == 1998:
                n_ai = 1
            for _ in range(n_ai):
                own = [ids[i]] + ([ids[rng.integers(N)]] if rng.random() < 0.03 else [])
                add_family(list(dict.fromkeys(own)), int(y), True)
            for _ in range(rng.poisson(lam_n[i] * np.exp(zn))):
                own = [ids[i]] + ([ids[rng.integers(N)]] if rng.random() < 0.03 else [])
                add_family(list(dict.fromkeys(own)), int(y), False)

    t201 = pd.DataFrame(app_rows, columns=["appln_id", "appln_auth", "appln_nr", "appln_filing_year", "earliest_filing_year",
                                           "docdb_family_id"])
    t202 = pd.DataFrame(tit_rows, columns=["appln_id", "appln_title_lg", "appln_title"])
    t203 = pd.DataFrame(abs_rows, columns=["appln_id", "appln_abstract_lg", "appln_abstract"])
    link = pd.DataFrame(link_rows, columns=["bvd_id", "appln_auth", "appln_nr"]).sample(frac=1, random_state=1)
    tr = pd.DataFrame([(k[0], k[1], v[1], v[0]) for k, v in truth.items()], columns=["bvd_id", "year", "ai_n", "nonai_n"])

    # ---- financials from equation (2)
    yfx = dict(zip(range(1990, 2017), rng.normal(0, 0.05, 27)))
    mu = rng.normal(0, 0.3, N)
    m_size = rng.normal(6.0, 1.0, N)
    g_cap = rng.normal(0.03, 0.02, N)
    cnt = tr.set_index(["bvd_id", "year"])
    fin = []
    for i in range(N):
        size, lcap = m_size[i] + rng.normal(0, 0.2), m_size[i] + rng.normal(3, 0.5)
        gl, gc = 0.0, g_cap[i]
        p = (0.5 * mu[i] + 4.0) / (1 - TRUE["theta1"]) + rng.normal(0, 0.2)
        for y in range(1990, 2017):
            e = rng.normal(0, 0.15)
            gl = 0.6 * gl - 0.1 * (size - m_size[i]) + 0.3 * e + rng.normal(0, 0.08)   # persistent growth
            gc = g_cap[i] + 0.6 * (gc - g_cap[i]) + 0.4 * e + rng.normal(0, 0.15)
            size_new, lcap_new = size + gl, lcap + gc
            dl, dc = size_new - size, lcap_new - lcap
            c = cnt.loc[(ids[i], y)].to_numpy() if (ids[i], y) in cnt.index else np.array([0, 0])
            p = (TRUE["theta1"] * p + TRUE["dl"] * dl + TRUE["dc"] * dc + TRUE["ai"] * np.log1p(c[0])
                 + TRUE["nonai"] * np.log1p(c[1]) + TRUE["size"] * size_new + yfx[y] + 0.5 * mu[i] + 2.0 + e)
            size, lcap = size_new, lcap_new
            if y >= 1998:
                fin.append([ids[i], y, np.exp(p + size), max(1, round(np.exp(size))), np.exp(lcap)])
    fin = pd.DataFrame(fin, columns=["bvd_id", "year", "operating_revenue", "employees", "fixed_assets"])
    fin["employees"] = fin["employees"].astype(float)
    if not a.clean:
        r = rng.random(len(fin))
        fin.loc[r < 0.005, "operating_revenue"] *= 50                       # outliers
        for col in ["operating_revenue", "employees", "fixed_assets"]:
            fin.loc[rng.random(len(fin)) < 0.02, col] = np.nan              # blanks
        fin.loc[rng.random(len(fin)) < 0.005, "fixed_assets"] = 0.0         # zeros
        fin = fin[rng.random(len(fin)) > 0.02]                               # missing firm-years (gaps)
    fin = fin.sample(frac=1, random_state=2)                                 # rows in no order

    for name, df in [("tls201_appln.csv", t201), ("tls202_appln_title.csv", t202), ("tls203_appln_abstr.csv", t203),
                     ("orbis_patent_link.csv", link), ("orbis_firms.csv", firms), ("orbis_financials.csv", fin)]:
        df.to_csv(os.path.join(a.out, name), index=False)
    tr.to_csv(os.path.join(a.out, "..", "truth", "truth_counts.csv"), index=False)
    pd.Series(TRUE).to_csv(os.path.join(a.out, "..", "truth", "planted.csv"), header=["value"])
    print("made-up files:", {n: len(d) for n, d in [("appln", t201), ("link", link), ("firms", firms), ("fin", fin)]})


if __name__ == "__main__":
    main()
