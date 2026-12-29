"""Build the firm-year panel of the paper (section 4, Appendices 1 and 2) from PATSTAT and ORBIS extracts.

Inputs (one folder, CSV files):
  tls201_appln.csv        appln_id, appln_auth, appln_nr, appln_filing_year, earliest_filing_year, docdb_family_id
  tls202_appln_title.csv  appln_id, appln_title_lg, appln_title
  tls203_appln_abstr.csv  appln_id, appln_abstract_lg, appln_abstract
  orbis_patent_link.csv   bvd_id, appln_auth, appln_nr
  orbis_firms.csv         bvd_id, country_iso, nace2
  orbis_financials.csv    bvd_id, year, operating_revenue, employees, fixed_assets   (blanks allowed)
Each choice the paper leaves open is a switch in settings.json.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

from keywords import normalise

NEEDED = {
    "tls201_appln.csv": ["appln_id", "appln_auth", "appln_nr", "appln_filing_year", "earliest_filing_year", "docdb_family_id"],
    "tls202_appln_title.csv": ["appln_id", "appln_title_lg", "appln_title"],
    "tls203_appln_abstr.csv": ["appln_id", "appln_abstract_lg", "appln_abstract"],
    "orbis_patent_link.csv": ["bvd_id", "appln_auth", "appln_nr"],
    "orbis_firms.csv": ["bvd_id", "country_iso", "nace2"],
    "orbis_financials.csv": ["bvd_id", "year"],
}


def load(folder, name, cols):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        sys.exit("STOP: input missing: " + name)
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    miss = [c for c in cols if c not in df.columns]
    if miss:
        sys.exit("STOP: %s lacks columns %s" % (name, miss))
    return df


def ai_applications(folder, kws, s):
    """appln_id of applications whose English title or abstract holds a keyword (switches kw_fields, kw_match, kw_language)."""
    pat = re.compile("|".join(re.escape(normalise(k)) for k in kws))
    hits = set()
    for field, name, lg, txt in [("title", "tls202_appln_title.csv", "appln_title_lg", "appln_title"),
                                 ("abstract", "tls203_appln_abstr.csv", "appln_abstract_lg", "appln_abstract")]:
        if field not in s["kw_fields"]:
            continue
        d = load(folder, name, NEEDED[name])
        if s["kw_language"]:
            d = d[d[lg] == s["kw_language"]]
        m = d[txt].fillna("").map(lambda t: bool(pat.search(normalise(t))))
        hits |= set(d.loc[m, "appln_id"])
    return hits


def patent_counts(folder, kws, s):
    """AI and non-AI counts per firm and year (switches count_unit, count_year, count_share, link_keys)."""
    a = load(folder, "tls201_appln.csv", NEEDED["tls201_appln.csv"])
    hits = ai_applications(folder, kws, s)
    a["ai"] = a["appln_id"].isin(hits)
    a["yr"] = pd.to_numeric(a[s["count_year"]], errors="coerce")
    unit = s["count_unit"]
    link = load(folder, "orbis_patent_link.csv", NEEDED["orbis_patent_link.csv"]).drop_duplicates()
    fa = link.merge(a[list(dict.fromkeys(s["link_keys"] + ["appln_id", unit]))], on=s["link_keys"], how="inner")
    # the unit's AI flag and year come from all its members, linked or not
    u = a.groupby(unit).agg(ai=("ai", "max"), yr=("yr", "min")).reset_index()
    fu = fa[["bvd_id", unit]].drop_duplicates().merge(u, on=unit)
    if s["count_share"] != "whole":
        sys.exit("STOP: only whole counting is written")
    c = fu.groupby(["bvd_id", "yr", "ai"]).size().unstack("ai", fill_value=0)
    c = c.reindex(columns=[False, True], fill_value=0)
    c.columns = ["nonai_n", "ai_n"]
    c = c.reset_index().rename(columns={"yr": "year"})
    c["year"] = c["year"].astype(int)
    return c


def build(folder, kws, s):
    y0, y1 = s["years"]
    cnt = patent_counts(folder, kws, s)
    ai_firms = set(cnt.loc[(cnt.ai_n > 0) & cnt.year.between(y0, y1), "bvd_id"])
    fin = load(folder, "orbis_financials.csv", NEEDED["orbis_financials.csv"] + [s["turnover"], s["employees"], s["fixed_capital"]])
    firms = load(folder, "orbis_firms.csv", NEEDED["orbis_firms.csv"])
    fin["year"] = fin["year"].astype(int)
    fin = fin[fin.bvd_id.isin(ai_firms) & fin.year.between(y0, y1)].copy()
    if fin.duplicated(["bvd_id", "year"]).any():
        sys.exit("STOP: two financial rows for one firm-year")
    for out, col in [("rev", s["turnover"]), ("emp", s["employees"]), ("cap", s["fixed_capital"])]:
        v = pd.to_numeric(fin[col], errors="coerce")
        fin[out] = v.where(v > 0)          # choice 14: at or below zero is missing
    if s["deflator"] != "none":
        sys.exit("STOP: only deflator = none is written")
    n_before = len(fin)
    if s["trim"] == "top1_accounting":     # choice 13
        drop = np.zeros(len(fin), bool)
        for v in ["rev", "emp", "cap"]:
            cut = fin[v].quantile(1 - s["trim_share"])
            drop |= (fin[v] > cut).to_numpy()
        fin = fin[~drop]
    elif s["trim"] != "none":
        sys.exit("STOP: unknown trim " + s["trim"])
    fin = fin.merge(cnt, on=["bvd_id", "year"], how="left").fillna({"ai_n": 0, "nonai_n": 0})
    fin = fin.merge(firms, on="bvd_id", how="left")
    f = np.log1p if s["log_counts"] == "log1p" else (lambda x: np.log(x.where(x > 0, 1)))
    fin["ai"] = f(fin["ai_n"].astype(float))
    fin["nonai"] = f(fin["nonai_n"].astype(float))
    fin["p"] = np.log(fin.rev / fin.emp)
    fin["size"] = np.log(fin.emp)
    fin["lcap"] = np.log(fin.cap)
    fin = fin.sort_values(["bvd_id", "year"]).reset_index(drop=True)
    prev = fin[["bvd_id", "year", "size", "lcap"]].copy()
    prev["year"] += 1                       # choice 20: growth needs the year just before
    fin = fin.merge(prev.rename(columns={"size": "size_l", "lcap": "lcap_l"}), on=["bvd_id", "year"], how="left")
    fin["dl"] = fin["size"] - fin["size_l"]
    fin["dc"] = fin["lcap"] - fin["lcap_l"]
    keep = ["bvd_id", "year", "country_iso", "nace2", "ai_n", "nonai_n", "p", "ai", "nonai", "dl", "dc", "size"]
    return fin[keep], {"firm_years_before_trim": n_before, "firm_years_after_trim": len(fin), "ai_firms": len(ai_firms)}
