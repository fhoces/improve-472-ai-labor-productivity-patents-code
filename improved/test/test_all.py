"""Checks of the build on made-up files. Made-up data never give a number of the paper; no printed result is used here.

  python test/test_all.py <paper pdf> <work folder>

The work folder gets fake/ (default made-up files, seed 472) and fakebig/ (6000 firms, clean, seed 7), made by
test/make_fake.py if absent. Writes <work folder>/out/checks.txt. Exit code 1 if a check fails.
"""
import contextlib
import io
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")
sys.path.insert(0, CODE)
from keywords import read_keywords  # noqa: E402
from panel import build  # noqa: E402
from gmm import estimate  # noqa: E402

REGS = ["ai", "nonai", "dl", "dc", "size"]
INST = ["p"] + REGS
SETTINGS = json.load(open(os.path.join(CODE, "settings.json")))


def chk(rows, name, ours, target, ok):
    rows.append(("passed" if ok else "FAILED", name, str(ours), str(target)))


def make(pdf, folder, args):
    if not os.path.exists(os.path.join(folder, "inputs", "orbis_financials.csv")):
        subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_fake.py"), pdf, os.path.join(folder, "inputs")] + args,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def t_keywords(rows, pdf):
    from pypdf import PdfReader
    kws = read_keywords(pdf)
    chk(rows, "T0 keywords read from the PDF (Table 5: 15 rows of 3 and 2 rows of 2)", len(kws), 49, len(kws) == 49)
    # the same words in the plain (non-layout) text of the page, in the same order
    for page in PdfReader(pdf).pages:
        t = page.extract_text()
        if "List of keywords related to Artificial Intelligence" in t:
            body = t.split("Keywords related to artificial intelligence")[1].split("Fig. 1")[0]
            plain = " ".join(body.split())
            break
    chk(rows, "T0b keywords joined equal the plain text of the table", " ".join(kws)[:40] + "...", plain[:40] + "...",
        " ".join(" ".join(kws).split()) == plain)
    return kws


def t_panel(rows, folder, kws, s):
    inp = os.path.join(folder, "inputs")
    panel, info = build(inp, kws, s)
    truth = pd.read_csv(os.path.join(folder, "truth", "truth_counts.csv"))
    m = panel.merge(truth, on=["bvd_id", "year"], how="left", suffixes=("", "_t")).fillna({"ai_n_t": 0, "nonai_n_t": 0})
    chk(rows, "T1 AI family counts per firm-year equal the truth (rows that differ)", int((m.ai_n != m.ai_n_t).sum()), 0,
        (m.ai_n == m.ai_n_t).all())
    chk(rows, "T1 non-AI family counts per firm-year equal the truth (rows that differ)", int((m.nonai_n != m.nonai_n_t).sum()),
        0, (m.nonai_n == m.nonai_n_t).all())
    ai_firms = set(truth.loc[(truth.ai_n > 0) & truth.year.between(2000, 2016), "bvd_id"])
    fin = pd.read_csv(os.path.join(inp, "orbis_financials.csv"))
    fin = fin[fin.bvd_id.isin(ai_firms) & fin.year.between(2000, 2016)].copy()
    # trimming, written again here: top 1% of each accounting variable, pooled, after non-positive values set to missing
    for c in ["operating_revenue", "employees", "fixed_assets"]:
        fin[c] = fin[c].where(fin[c] > 0)
    keep = np.ones(len(fin), bool)
    for c in ["operating_revenue", "employees", "fixed_assets"]:
        keep &= ~(fin[c] > np.nanpercentile(fin[c], 99)).to_numpy()
    fk = fin[keep]
    same = set(zip(fk.bvd_id, fk.year)) == set(zip(panel.bvd_id, panel.year))
    chk(rows, "T2 firms in the panel are the AI firms of the truth with kept financials", len(set(panel.bvd_id)),
        len(set(fk.bvd_id)), set(panel.bvd_id) == set(fk.bvd_id))
    chk(rows, "T3 kept firm-years equal the trimming written again", len(panel), len(fk), same)
    # variables written again
    fk = fk.set_index(["bvd_id", "year"])
    q = panel.set_index(["bvd_id", "year"])
    p2 = np.log(fk.operating_revenue / fk.employees).reindex(q.index)
    lag = fk.reindex(pd.MultiIndex.from_arrays([q.index.get_level_values(0), q.index.get_level_values(1) - 1]))
    dl2 = np.log(fk.employees.reindex(q.index).to_numpy()) - np.log(lag.employees.to_numpy())
    dc2 = np.log(fk.fixed_assets.reindex(q.index).to_numpy()) - np.log(lag.fixed_assets.to_numpy())
    gaps = []
    for name, a, b in [("p", q.p.to_numpy(), p2.to_numpy()), ("dl", q.dl.to_numpy(), dl2), ("dc", q.dc.to_numpy(), dc2),
                       ("ai", q.ai.to_numpy(), np.log1p(q.ai_n.to_numpy()))]:
        both = np.isfinite(a) & np.isfinite(b)
        gaps.append(float(np.nanmax(np.abs(a[both] - b[both]))) if both.any() else 0.0)
        gaps.append(int((np.isfinite(a) != np.isfinite(b)).sum()))
    chk(rows, "T4 p, dl, dc, ai written again: largest gap and blanks that differ", gaps, "< 1e-9 and 0",
        max(gaps[0::2]) < 1e-9 and sum(gaps[1::2]) == 0)
    return panel


def pydynpd_fit(panel, lags, dummies, timedumm):
    from pydynpd import regression
    d = panel.copy()
    d["id"] = d.bvd_id.astype("category").cat.codes
    cols = ["id", "year", "p"] + REGS
    dn = ""
    if dummies:
        D = pd.get_dummies(d[dummies].astype(str), dtype=float)
        D = D[[c for c in D.columns if c not in {f"{v}_{sorted(d[v].astype(str).unique())[0]}" for v in dummies}]]
        d = pd.concat([d, D], axis=1)
        cols += list(D.columns)
        dn = " ".join(D.columns)
    a, b = lags
    cmd = f"p L1.p {' '.join(REGS)} {dn} | gmm(p, {a}:{b}) gmm({' '.join(REGS)}, {a}:{b})"
    cmd += f" iv({dn})" if dn else ""
    cmd += " | onestep collapse" + (" timedumm" if timedumm else "")
    with contextlib.redirect_stdout(io.StringIO()):
        m = regression.abond(cmd, d[cols], ["id", "year"])
    return m.models[0].regression_table


def t_engine(rows, panel, s):
    for lags, dums in [((2, 2), []), ((2, 3), []), ((2, 3), ["nace2", "country_iso"]), ((2, 3), ["year"])]:
        # pydynpd's timedumm puts year dummies in both equations, as xtabond2's iv() does by default
        ref = pydynpd_fit(panel, lags, [d for d in dums if d != "year"], "year" in dums)
        st = dict(s, diff_lags=list(lags), level_lag=lags[0] - 1, dummies=dums, dummies_eq="both")
        res, _ = estimate(panel, REGS, INST, st)
        dc = float(np.abs(res.coef.to_numpy()[:6] - ref.coefficient.to_numpy()[:6]).max())
        ds = float(np.abs(res.se.to_numpy()[:6] - ref.std_err.to_numpy()[:6]).max())
        chk(rows, f"T5 our GMM against pydynpd, lags {lags}, dummies {dums or 'none'} (both equations): largest gap in coefficients, SE",
            f"{dc:.1e}, {ds:.1e}", "< 1e-6", dc < 1e-6 and ds < 1e-6)


def t_recovery(rows, folder, kws, s):
    panel, _ = build(os.path.join(folder, "inputs"), kws, dict(s, trim="none"))
    res, info = estimate(panel, REGS, INST, s)
    planted = pd.read_csv(os.path.join(folder, "truth", "planted.csv"), index_col=0)["value"]
    mapping = {"p_l1": "theta1", "ai": "ai", "nonai": "nonai", "dl": "dl", "dc": "dc", "size": "size"}
    for k, v in mapping.items():
        z = (res.coef[k] - planted[v]) / res.se[k]
        chk(rows, f"T6 {k}: estimate (SE) against the planted value on 6000 clean made-up firms, |z| < 4",
            f"{res.coef[k]:.4f} ({res.se[k]:.4f}), z={z:.2f}", planted[v], abs(z) < 4)


def run(pdf, work, s=SETTINGS, which=("kw", "panel", "engine", "recovery")):
    rows = []
    make(pdf, os.path.join(work, "fake"), [])
    make(pdf, os.path.join(work, "fakebig"), ["--firms", "6000", "--seed", "7", "--clean"])
    kws = t_keywords(rows, pdf) if "kw" in which else read_keywords(pdf)
    if "panel" in which or "engine" in which:
        panel = t_panel(rows, os.path.join(work, "fake"), kws, s) if "panel" in which else \
            build(os.path.join(work, "fake", "inputs"), kws, s)[0]
    if "engine" in which:
        t_engine(rows, panel, s)
    if "recovery" in which:
        t_recovery(rows, os.path.join(work, "fakebig"), kws, s)
    return rows


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    pdf, work = sys.argv[1], sys.argv[2]
    rows = run(pdf, work)
    lines = ["\t".join(r) for r in rows]
    n_ok = sum(r[0] == "passed" for r in rows)
    lines.append(f"{n_ok} of {len(rows)} checks passed. Made-up data: no number of the paper.")
    os.makedirs(os.path.join(work, "out"), exist_ok=True); open(os.path.join(work, "out", "checks.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if n_ok == len(rows) else 1)
