# -*- coding: utf-8 -*-
"""Rendered-PDF cross-reference gate.

Why this exists
---------------
The ten source-level gates all passed while the delivered PDF printed
"Section V-C0a", "Section VI-C0a" and "Section III-A0a".  The labels were
defined, every ref resolved, the .aux was fresh, and no source-level check could
see the defect: it exists only in the printed number, produced when a
\\label hangs on a \\paragraph inside this document class.  A gate has to read
the same artefact the reader receives.

This gate extracts the text of each final PDF and rejects two forms that can
only come from a broken cross-reference:

  * a section-like number carrying a trailing letter suffix, e.g. V-C0a;
  * the unresolved marker "??" emitted by LaTeX for an undefined reference.
"""

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PDFS = [
    os.path.join(ROOT, "submission", "paper_en", "main.pdf"),
    os.path.join(ROOT, "submission", "paper_en", "SI_main.pdf"),
]

# "V-C0a" / "III-A0a": a valid section number is [IVX]+ optionally -[A-Z],
# never followed by digits and a lowercase paragraph letter.
MALFORMED = re.compile(r"\b(?:[IVX]+|[A-Z])-(?:[A-Z]|[IVX]+)\d+[a-z]?\b")
UNRESOLVED = re.compile(r"\?\?")

# A PDF that yields less text than this is the wrong file (or pdftotext failed).
MIN_CHARS = 5000


def extract(pdf):
    out = subprocess.check_output(["pdftotext", pdf, "-"],
                                  stderr=subprocess.PIPE)
    return out.decode("utf-8", errors="replace")


def scan_text(text):
    """Return (malformed matches, unresolved markers) in already-rendered text."""
    bad = [m.group(0) for m in MALFORMED.finditer(text)]
    qq = [m.start() for m in UNRESOLVED.finditer(text)]
    return bad, qq


def main():
    failed = False
    for pdf in PDFS:
        if not os.path.exists(pdf):
            print("[FAIL] missing PDF: %s" % pdf)
            failed = True
            continue
        text = extract(pdf)
        bad, qq = scan_text(text)
        name = os.path.relpath(pdf, ROOT).replace("\\", "/")
        if len(text) < MIN_CHARS:
            print("[FAIL] %s: only %d extracted characters (gate read the wrong file)"
                  % (name, len(text)))
            failed = True
            continue
        if bad:
            print("[FAIL] %s: malformed section-like reference(s) %s"
                  % (name, sorted(set(bad))))
            failed = True
        if qq:
            print("[FAIL] %s: unresolved reference marker '??' %d time(s)"
                  % (name, len(qq)))
            failed = True
        if not bad and not qq:
            print("[ok] %s: %d chars, no malformed refs, no '??'" % (name, len(text)))
    if failed:
        return 1
    print("RESULT: rendered PDF text carries no malformed or unresolved references")
    return 0


if __name__ == "__main__":
    sys.exit(main())
