"""Run the whole chain: keyword list from the paper's PDF, firm-year panel from PATSTAT and ORBIS extracts, Table 3 full model.

  python code/run_all.py <inputs folder> <paper pdf> [<out folder>] [<settings.json>]

The inputs folder holds the six CSV files named in panel.py. The paper's PDF is the open-access file of the article.
Writes <out>/panel.csv, <out>/table3_full_model.csv and <out>/table3_info.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from keywords import read_keywords  # noqa: E402
from panel import build  # noqa: E402
from gmm import estimate  # noqa: E402

REGS = ["ai", "nonai", "dl", "dc", "size"]
INST = ["p", "ai", "nonai", "dl", "dc", "size"]   # section 3: every explanatory variable instrumented, p for the lagged dependent


def main(inputs, pdf, out, settings_path):
    if not os.path.isdir(inputs):
        sys.exit("STOP: inputs folder missing: " + inputs)
    if not os.path.exists(pdf):
        sys.exit("STOP: paper PDF missing: " + pdf)
    s = json.load(open(settings_path))
    os.makedirs(out, exist_ok=True)
    kws = read_keywords(pdf)
    panel, pinfo = build(inputs, kws, s)
    panel.to_csv(os.path.join(out, "panel.csv"), index=False)
    res, info = estimate(panel, REGS, INST, s)
    res.loc[["p_l1"] + REGS].to_csv(os.path.join(out, "table3_full_model.csv"), float_format="%.6f")
    info.update(pinfo)
    info["keywords"] = len(kws)
    json.dump(info, open(os.path.join(out, "table3_info.json"), "w"), indent=1)
    print(res.loc[["p_l1"] + REGS].round(4).to_string())
    print(json.dumps(info))
    return res, info, panel


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    a = sys.argv[1:]
    main(a[0], a[1], a[2] if len(a) > 2 else "out", a[3] if len(a) > 3 else os.path.join(HERE, "settings.json"))
