# Improvement report: AI patent applications and firm labor productivity (Table 3, full model)

| | |
|---|---|
| Study | The impact of artificial intelligence on labor productivity |
| Authors | Giacomo Damioli, Vincent Van Roy and Daniel Vertesy, 2021 |
| Version used | Eurasian Business Review 11:1-25 (2021), open access, https://link.springer.com/article/10.1007/s40821-020-00172-8 |
| Census score before | 3 of 7: method described in detail; no code or data published |
| Census score after | 4 of 7: code written from the paper, from patent and firm records to Table 3, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 28 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 5.66 dollars at API list prices: 3.12 for the searches, the code and its checks and 2.54 for the second check and this repository |

## 1. Summary
The paper estimates that AI patent applications raise firm labor productivity (Table 3, full model: 0.032, standard error 0.011), from patent records (PATSTAT) joined to firm accounts (ORBIS), but published no code, and both data sources are sold under licence. This repository adds code, written from the paper, that runs the whole chain: the AI keyword list read from the paper, the patent family counts, the firm-year panel and the one-step system GMM of equation 2. It was tested only on made-up files shaped like PATSTAT and ORBIS extracts, so it gives no number of the paper; a holder of the two licences can run it.

## 2. What the authors published
The article only. Footnote 4 says that some results are "available from the authors upon request". Searched on 28 December 2026: GitHub (three searches on the title words and the authors' names: nothing of theirs); DataCite, which covers Zenodo, Harvard Dataverse, openICPSR, figshare and OSF (title, authors and DOI: nothing); Zenodo by author names (nothing of theirs beyond a copy of the article); the JRC data catalogue (the service was down for scripts) and the article page at the publisher (refused the script; an earlier saved copy of the page has no supplementary file and no data statement). The census search of 18 November 2026 also found nothing on Harvard Dataverse or OSF.

## 3. What was improved
`code/keywords.py` reads the 49 AI keywords of Table 5 from the paper's PDF. Nothing of the list is typed into the code.

`code/panel.py` builds the firm-year panel of section 4. It flags an application as AI when its English title or abstract holds a keyword, groups applications into patent families, links them to firms through the application number, counts AI and non-AI families per firm and year, keeps firms with at least one AI family in 2000 to 2016, trims the top 1 percent of the accounting variables, and computes log labor productivity (turnover per employee), employment and fixed capital growth, firm size and the log patent counts (Table 6).

`code/gmm.py` estimates equation 2 by one-step system GMM with collapsed instruments, every explanatory variable treated as endogenous, twice-lagged instruments, sector, country and year dummies in the level equation, and robust standard errors clustered by firm (section 3). `code/run_all.py` runs the three steps with one command. Every open choice is a named switch in `code/settings.json`.

## 4. How it was checked
All checks on made-up files, run by the builder (17 of 17 passed):
- The keyword list read from the PDF has 49 entries and joins to the same text as the plain extraction of the table.
- The AI and non-AI family counts equal those the made-up generator built, in every firm-year (0 rows differ). The traps included keywords only in abstracts, in capitals or hyphenated, keywords in non-English records, families with several members and two owners, and the same application number at two patent offices.
- The firms, the kept firm-years after trimming, and labor productivity, growth rates and log counts equal a second version written in the test (largest gap 0).
- The estimator equals pydynpd 0.2.2, an independent free implementation of Stata's xtabond2, on four specifications (with no dummies, with sector and country dummies, with year dummies): largest gap 1e-12 in coefficients and in standard errors. pydynpd cannot express the paper's level-equation lag or dummies in the level equation only, so these checks use the xtabond2 convention, which the code offers as a switch.
- On 6000 made-up firms built from equation 2 with known values, the frozen specification recovers every value within 4 standard errors (AI patent applications: 0.031, standard error 0.014, against 0.03 planted). This band is wide: for AI patent applications it would also pass an effect of zero. It is the only check of the builder that runs the specification of the paper (level-equation lag and dummies in the level equation only).
- Six planted errors were each caught: keywords in titles only, counts per application instead of per family, a link on the application number alone, no trimming, first-lag instruments, and dummies dropped by the estimator.
- A run from a clean copy gave identical outputs.
- A second check, by another agent who wrote the chain again from the paper and the written specification before reading this code, gave the same panel counts and the same coefficients and standard errors to six decimals, on both sets of made-up files, under the specification of the paper. This covers what the pydynpd checks cannot. Of three errors planted by the second check, two were caught (one-step weight without the terms that link the two equations; trimming cut-offs taken from all firms before the sample is chosen). The third (the year of a family taken from its members' filing years instead of the earliest filing year) changes nothing on the made-up files, where the two always agree; a family year taken from the latest member was caught.
- The second check found one error and fixed it: the degrees of freedom of the Hansen test counted a year dummy for every year of the sample and the constant as separate parameters, though they are collinear. The code reported 5 degrees of freedom where there are 6. No coefficient or standard error moved.
The Hansen statistic and the number of instruments are computed but were not checked against another program. The AR(1) and AR(2) tests of Table 3 are not computed.

## 5. What it does not do
It has never run on PATSTAT or ORBIS data and gives no number of the paper. The estimates printed by a run on made-up files say nothing about AI. It does not reproduce the JRC text-mining tool (TIM) that the authors used: its matching rules are not printed, so the AI families found by this code may differ from theirs. The paper prints some keywords as word stems ("Machine learn", "Deep learn", "Self drive"). The code matches each keyword as a plain piece of text, so "self drive" does not find "self-driving". This rule is ours, not the authors'. It does not compute the subsample columns of Table 3, Table 4 or the robustness tables, though the switches allow the periods to be changed.

## 6. Choices the paper does not state
Twenty-two choices, each with its default and its place in the paper, are listed in `out/choices.tsv`. The ones most likely to move the result: how keywords are matched (substring, no stemming); the year a family is counted in (earliest filing year); the log of zero counts (ln(1 + count)); the trimming rule (top 1 percent of turnover, employees and fixed capital, pooled); the instrument lags (the paper says "twice-lagged" and that the lag limits were tuned to the autocorrelation tests, but does not print the final limits); dummies in the level equation only; and no deflator or currency conversion, which the paper does not mention. The paper reports 107 instruments for the full model; a run on the real data can use that count to choose among the lag options. With the default lags the code uses 12 instruments for the six explanatory variables, plus the dummies and the constant, so the test of Hansen has 6 degrees of freedom. The paper's Hansen statistics (11.59, marked significant at 5 percent; 15.81, marked at 1 percent) fit 4 or 5 degrees of freedom better than 6, which suggests that the authors' instrument set differs from the default by one or two columns.

## 7. How to get the data
PATSTAT (Spring 2018 edition, tables tls201, tls202 and tls203): European Patent Office, under licence. ORBIS patent link and ORBIS companies (operating revenue, employees, fixed assets, country, NACE code): Bureau van Dijk, by subscription. Neither was obtained here. The paper's PDF is open access (CC BY 4.0) at the publisher. The repository holds no data; the made-up files are made by `test/make_fake.py`.

## 8. How to run it
Python 3.11 with the packages in `improved/code/requirements.txt` (numpy 1.26.4, pandas 2.2.3, scipy 1.13.1, pypdf 7.4.2; pydynpd 0.2.2 for the tests only). The paper's PDF, open access at the publisher, is needed for the keyword list.

From the folder `improved/`:
- On licensed data, as six CSV files with the columns listed at the top of `code/panel.py`: `python code/run_all.py <inputs folder> <paper pdf> out`
- Tests (they make the made-up files in `fake/` and `fakebig/` first): `python test/test_all.py <paper pdf> .` and `python test/planted.py <paper pdf> .`

## 9. Files
`improved/code/`: the chain and its settings. `improved/test/`: the made-up file generator, the checks and the planted errors. `improved/out/`: the checks, the planted errors, the choices, and the coefficients of a run on the small made-up files. `improved/inputs/SOURCES.tsv`: where each input comes from.
