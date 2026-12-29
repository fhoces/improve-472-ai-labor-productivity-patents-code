"""Read the AI keyword list of Table 5 (Appendix 1) from the paper's PDF. Nothing is typed here.

The table is printed in three columns. The text of the page is taken in layout mode and each line is split where two or more
spaces separate the columns. Rows run from the line after the header "Keywords related to artificial intelligence" to the
line that starts with "Based on".
"""
import re
import sys


def read_keywords(pdf_path):
    from pypdf import PdfReader
    reader = PdfReader(pdf_path)
    for page in reader.pages:
        text = page.extract_text(extraction_mode="layout")
        if "List of keywords related to Artificial Intelligence" not in text:
            continue
        lines = text.splitlines()
        start = next(i for i, l in enumerate(lines) if l.strip().lower() == "keywords related to artificial intelligence")
        out = []
        for l in lines[start + 1:]:
            if l.strip().startswith("Based on"):
                break
            out += [c.strip() for c in re.split(r"\s{2,}", l.strip()) if c.strip()]
        return out
    sys.exit("STOP: the page of Table 5 was not found in " + pdf_path)


def normalise(s):
    """Lower case; hyphens and slashes become spaces; runs of spaces become one (switch kw_match)."""
    s = re.sub(r"[-/]", " ", str(s).lower())
    return re.sub(r"\s+", " ", s).strip()


if __name__ == "__main__":
    for k in read_keywords(sys.argv[1]):
        print(k)
