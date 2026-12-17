"""The delivered LaTeX must be the LaTeX the delivered PDF was built from.

Why this exists.  Every other gate in this tree reads paper/en/ and the
generated numbers.  None of them reads resubmit-workbuddy/Revised-Manuscript.tex,
which is shipped to the editor "for convenience" and listed in the
Resubmission Checklist.  In round 7 the manuscript was reorganised into three
scientific questions and the PDF was rebuilt, but that convenience copy was
left at the previous structure: its \\section list still read
Method / Benchmark and Experimental Setup / Experiments.  Every gate passed,
because the stale file lives outside the tree the gates read.

What is checked (byte equality, no tolerance):

  1. Revised-Manuscript.tex            ==  paper/en/main.tex
  2. LaTeX-source.zip:paper_en/*.tex   ==  paper/en/*.tex
  3. Supplementary.zip:SI_main.tex     ==  paper/en/SI_main.tex

and then the consequence the reader would see, stated in words the reader
would use: the \\section list of every delivered .tex equals the \\section list
of the manuscript the letter describes.  Byte equality already implies it; the
second check is what makes the failure legible when it happens.

Usage:  python code/check_delivered_sources.py [--root DIR]
        (--root lets the falsification probe point it at a tampered copy)
"""
import argparse
import hashlib
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def sections(tex):
    """Top-level \\section titles in order.

    Comments and macro definitions are dropped first: the preamble defines
    \\dataavailability as \\section*{...} and would otherwise contribute five
    back-matter headings that are not sections of the manuscript.
    """
    body = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
    body = re.sub(r"(?m)^\s*\\newcommand.*$", "", body)
    return re.findall(r"\\section\*?\{([^}]*)\}", body)


def check(root):
    src = os.path.join(root, "paper", "en")
    out = os.path.join(root, "resubmit-workbuddy")
    fails = []
    notes = []

    def same_bytes(a, b, label):
        ha, hb = _sha(a), _sha(b)
        if ha != hb:
            fails.append("%s differs (%s vs %s)" % (label, ha[:12], hb[:12]))

    # 1. the standalone convenience copy
    main_tex = os.path.join(src, "main.tex")
    delivered = os.path.join(out, "Revised-Manuscript.tex")
    if not os.path.isfile(delivered):
        fails.append("Revised-Manuscript.tex is missing")
    else:
        same_bytes(open(main_tex, "rb").read(), open(delivered, "rb").read(),
                   "Revised-Manuscript.tex vs paper/en/main.tex")

    # 2-3. the two archives
    for zp, prefix, members in (
        ("LaTeX-source.zip", "paper_en/", None),
        ("Supplementary.zip", "", ["SI_main.tex"]),
    ):
        path = os.path.join(out, zp)
        if not os.path.isfile(path):
            fails.append("%s is missing" % zp)
            continue
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            for n in names:
                if n.endswith("/"):
                    continue
                rel = n[len(prefix):] if n.startswith(prefix) else n
                if members is not None and rel not in members:
                    continue
                local = os.path.join(src, rel)
                if not os.path.isfile(local):
                    continue
                same_bytes(z.read(n), open(local, "rb").read(),
                           "%s:%s" % (zp, n))

    # 4. the visible consequence: section lists agree
    want = sections(open(main_tex, encoding="utf-8").read())
    got = (sections(open(delivered, encoding="utf-8").read())
           if os.path.isfile(delivered) else [])
    if want != got:
        fails.append("section list differs: delivered has %d sections %s"
                     % (len(got), got))
    notes.append("manuscript sections (%d): %s" % (len(want), " | ".join(want)))

    return fails, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    args = ap.parse_args()
    fails, notes = check(args.root)
    for n in notes:
        print("  " + n)
    for f in fails:
        print("  [FAIL] " + f)
    print("RESULT: %s" % ("delivered sources match the manuscript they were built from"
                          if not fails else "%d mismatch(es)" % len(fails)))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
