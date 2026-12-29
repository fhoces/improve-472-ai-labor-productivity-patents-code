# Improvement of "The impact of artificial intelligence on labor productivity" (Damioli, Van Roy and Vertesy)

Eurasian Business Review 11:1-25, 2021 (open access, CC BY 4.0).

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, for the whole chain behind Table 3 (full model), from patent and firm records to the effect of AI patent applications on
labor productivity, with tests on made-up files. The code has never run on the authors' data. Everything is in `improved/`. It holds none of the
authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://link.springer.com/article/10.1007/s40821-020-00172-8 (PDF: https://link.springer.com/content/pdf/10.1007/s40821-020-00172-8.pdf).
  The code reads the AI keyword list of Table 5 from this PDF. The authors published no code and no data. Section 2 of the report lists the places searched.
- **PATSTAT** (Spring 2018 edition; tables tls201_appln, tls202_appln_title, tls203_appln_abstr): European Patent Office, under licence,
  https://www.epo.org/searching-for-patents/business/patstat.html.
- **ORBIS patent link and ORBIS companies** (firm identifiers, country, NACE code, operating revenue, employees, fixed assets): Bureau van Dijk
  (Moody's), by subscription.

## Running

Python 3.11 with the packages in `improved/code/requirements.txt`. From `improved/`:

    python code/run_all.py <inputs folder> <paper pdf> out     # the chain, on six CSV files (columns at the top of code/panel.py)
    python test/test_all.py <paper pdf> .                      # makes the made-up files, runs 17 checks, about a minute
    python test/planted.py <paper pdf> .                       # six planted errors, each must make a check fail

Every choice the paper leaves open is a switch in `code/settings.json`, listed with its place in the paper in `out/choices.tsv`.
