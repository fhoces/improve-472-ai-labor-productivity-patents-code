"""Planted errors (frozen note, P1 to P6). Each must make at least one check of test_all.py fail.

  python test/planted.py <paper pdf> <work folder>
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_all as T  # noqa: E402

S = T.SETTINGS
PLANTS = [
    ("P1 keywords matched in titles only", dict(S, kw_fields=["title"]), ("panel",), None),
    ("P2 counted per application, not per family", dict(S, count_unit="appln_id"), ("panel",), None),
    ("P3 link on the application number alone", dict(S, link_keys=["appln_nr"]), ("panel",), None),
    ("P4 no trimming", dict(S, trim="none"), ("panel",), None),
    ("P5 difference-equation instruments at lag 1", dict(S, diff_lags=[1, 1]), ("recovery",), None),
    ("P6 dummies dropped in silence by the estimator", S, ("engine",), "drop_dummies"),
]


def main(pdf, work):
    warnings.filterwarnings("ignore")
    out, all_caught = [], True
    real = T.estimate
    for name, s, which, patch in PLANTS:
        if patch == "drop_dummies":
            T.estimate = lambda panel, regs, inst, st: real(panel, regs, inst, dict(st, dummies=[]))
        rows = T.run(pdf, work, s, which=("kw",) + which)
        T.estimate = real
        failed = [r[1].split(":")[0] for r in rows if r[0] == "FAILED"]
        caught = bool(failed)
        all_caught &= caught
        out.append(f"{'caught' if caught else 'NOT CAUGHT'}\t{name}\t{len(failed)} checks failed: {'; '.join(failed)[:300]}")
    out.append(("all planted errors caught" if all_caught else "SOME PLANTED ERROR NOT CAUGHT"))
    open(os.path.join(work, "out", "planted.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    sys.exit(0 if all_caught else 1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
