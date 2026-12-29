# Code written from the paper: AI patent applications and labor productivity (Table 3, full model)

The report of this improvement is [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

- `code/keywords.py`: reads the 49 keywords of Table 5 from the paper's PDF.
- `code/panel.py`: AI flag on English titles and abstracts, patent family counts by earliest filing year, link to firms, firm-year panel 2000 to 2016, trimming, the variables of Table 6.
- `code/gmm.py`: one-step system GMM with collapsed instruments, robust standard errors, Hansen statistic.
- `code/run_all.py`: the three steps with one command. `code/settings.json`: every switch.
- `test/make_fake.py`, `test/test_all.py`, `test/planted.py`: made-up files shaped like PATSTAT and ORBIS extracts, the checks, the planted errors.
- `out/`: results of the checks and of a run on the small made-up files. They say nothing about AI.
