"""Distance between a float's first citation and the page it is printed on.

A reader who meets "Table 4" on page 23 and finds the table on page 30 has to
hold the argument in their head while turning pages.  The rule enforced here is
that a figure or table is printed on the page where it is first cited, or on
the next one.

The rule has one exemption, and it is a property of the page grid rather than a
weakening of the standard.  A two-column float (``figure*``/``table*``) occupies
the whole top block of a page, so two of them cannot share that block unless
their combined height stays under ``\\dbltopfraction``; when two are declared
within a page of each other the second is pushed one page beyond the block the
first did not take.  One page of slack is therefore structural for that class,
and two is the tolerance applied to it.  Single-column floats keep one page.
The class is read from the source, not guessed from the PDF, so a single-column
float never inherits the exemption.

Two traps, both measured rather than assumed:

* The MDPI class prints a line number in the right margin of every line.  With
  ``pdftotext -layout`` those numbers land *inside* the running text, so
  "Supplementary Table 4" extracts as "Supplementary 632 Table 4" and a
  look-behind that excludes the supplementary prefix stops matching.  The
  first version of this measurement therefore reported Table 4 as eight pages
  away from its citation when it was on the same page.  Line numbers are
  stripped per line before anything is matched.
* Chinese captions are "图 1. " and Chinese citations are "图 1 给出" / "图 1c）",
  so the caption is identified by the full stop and the citation by its
  absence.
"""

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_GAP = {"single": 1, "dbl": 2}


def pages(path, layout=True):
    """Page texts of a PDF.

    ``layout=True`` keeps the visual order of the two columns, which is what a
    caption's page number means.  A *citation*, by contrast, has to be read in
    reading order: in the layout-preserving extraction a column break can
    detach "Supplementary" from its "Table 4" and leave "Table 4 lists the" on
    the page where the other column happens to start, which reported a
    five-page float gap that did not exist.  Callers that only need to know
    whether a float is cited pass ``layout=False``.
    """
    args = ["pdftotext"] + (["-layout"] if layout else []) + [path, "-"]
    raw = subprocess.run(args, capture_output=True)
    text = raw.stdout.decode("utf-8", "replace")
    out = []
    for page in text.split("\f"):
        lines = [re.sub(r"\s+\d{3,4}\s*$", "", ln) for ln in page.split("\n")]
        out.append(" ".join(" ".join(lines).split()))
    return out


def twocolumn(lang):
    """True when the manuscript is typeset in two columns.

    The one-page/two-page split in MAX_GAP exists because a full-width float
    (``table*``) claims the whole top block of a page: two of them cannot share
    it, so one page of slack is structural for that class and two for the other.
    In a *single-column* document every float is full width, so the structural
    slack is the same two pages for all of them; applying the one-page rule to
    a table that occupies most of a page asks for something the page grid does
    not allow.  The class is read from the document class rather than assumed
    from the language.
    """
    src = os.path.join(ROOT, "submission", "paper_%s" % lang, "main.tex")
    if not os.path.exists(src):
        return False
    with open(src, encoding="utf-8") as fh:
        head = fh.read(2000)
    m = re.search(r"\\documentclass(\[[^\]]*\])?\{([^}]+)\}", head)
    if not m:
        return False
    opts = (m.group(1) or "").lower()
    cls = m.group(2).lower()
    if "onecolumn" in opts:
        return False
    # IEEEtran's `journal` option is two-column; ctexart/ctexrep default to one.
    return "ieeetran" in cls or "twocolumn" in opts


def float_classes(lang):
    """Map (kind, number) to "single" or "dbl", in source declaration order.

    LaTeX numbers a float when \\begin{...} is processed and places it later, so
    declaration order is numbering order.  Tables pulled in with
    \\input{gen_tab_*} are classified from the included file.
    """
    src = os.path.join(ROOT, "submission", "paper_%s" % lang, "main.tex")
    if not os.path.exists(src):
        return {}
    with open(src, encoding="utf-8") as fh:
        text = fh.read()
    two = twocolumn(lang)
    kinds, classes = {"figure": 0, "table": 0}, {}
    pat = re.compile(r"\\begin\{(figure\*?|table\*?)\}"
                     r"|\\input\{(gen_tab_[A-Za-z0-9_]+)\}")
    for m in pat.finditer(text):
        if m.group(1):
            base = m.group(1).rstrip("*")
            kinds[base] += 1
            classes[(base.capitalize(), kinds[base])] = (
                "dbl" if (not two or m.group(1).endswith("*")) else "single")
        else:
            inc = os.path.join(os.path.dirname(src), m.group(2) + ".tex")
            if not os.path.exists(inc):
                continue
            with open(inc, encoding="utf-8") as fh:
                head = fh.read(400)
            star = re.search(r"\\begin\{table\*?\}", head)
            kinds["table"] += 1
            classes[("Table", kinds["table"])] = (
                "dbl" if (not two or (star and star.group(0).startswith(
                    "\\begin{table*}"))) else "single")
    return classes


def captions_in(page, lang):
    """(kind, number) for every float caption on one page of extracted text.

    Split out of measure() so the probe can feed it a synthetic page.  The
    exclusion of "Supplementary Table N." is the part that needs testing: it
    must drop the pointer and keep the caption, and a regex that dropped both
    would make the whole gate silent without anything failing.
    """
    if lang == "en":
        # The two-column text layer breaks "Supplementary Table 18" across a
        # line and may interleave a page number into the break
        # ("Supplementary 632 Table 18"), so the lookbehind below otherwise sees
        # "Table 18." with no prefix: the pointer is read as a caption of a
        # main-text table that nothing cites.  Collapse the prefix, including
        # an interleaved page number, before matching.
        page = re.sub(r"Supplementary\s+(?:\d+\s+)?Table",
                      "Supplementary Table", page)
        # A caption is "Table 3." / "Figure 4."; a *reference* to the
        # supplement is "Supplementary Table 16." and is not a float in this
        # document.  The caption pattern has to exclude the supplement prefix
        # for the same reason the citation pattern does: once a caption or a
        # note points at an SI table ("the full sweep is Supplementary
        # Table 16"), the unqualified pattern read that pointer as a main-text
        # caption and then reported the table as never cited twice over.
        #
        # Two more caption shapes exist because the manuscript is no longer
        # typeset by MDPI.  In the IEEE two-column build a table caption is
        # "TABLE III" in capitals and a figure caption is "Fig. 3." with the
        # abbreviation, not "Figure 3."; an instrument that knew only the MDPI
        # shapes found exactly one float in an 18-page paper and reported
        # "every float is cited within one page" -- a pass bought by seeing
        # nothing.  All three shapes are accepted so the gate keeps working in
        # either layout.
        out = []
        # IEEE Access floats: the caption begins "FIGURE 1" or "TABLE 3" (full
        # capitals, Arabic numeral).  The page text is whitespace-collapsed
        # before it reaches this function, so the caption sits after a space
        # rather than at a line start; matching only ^ would see no float at
        # all.  Only the capitalised form counts.  A lower-case "Table 18."
        # in this layout is a citation, and in a two-column text layer the
        # pointer to a supplement can lose its "Supplementary" prefix when the
        # column interleaves ("Supplementary Section S14. Table 18."), so
        # admitting the lower-case form manufactured a main-text Table 18 that
        # nothing cites.  An earlier version also read any "Fig. N." followed
        # by a capitalised word as a caption, which moved the printed page of
        # Figure 1 three pages late.
        for m in re.finditer(r"(?:^|\s)(FIGURE|TABLE)\s+([IVX]+|\d+)\b", page):
            kind = "Figure" if m.group(1) == "FIGURE" else "Table"
            num = int(m.group(2)) if m.group(2).isdigit() else roman_to_int(m.group(2))
            out.append((kind, num))
        return out
    cap_re = re.compile(r"(?<!补充材料)(?<!材料)([图表])\s*(\d+)\.")
    out = []
    for m in cap_re.finditer(page):
        kind = "Figure" if m.group(1) in ("Figure", "图") else "Table"
        out.append((kind, int(m.group(2))))
    return out


def roman_to_int(s):
    """Table number of an IEEE caption ("TABLE IV") as an integer."""
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total, prev = 0, 0
    for ch in reversed(s):
        v = vals[ch]
        total += v if v >= prev else -v
        prev = max(prev, v)
    return total


def measure(path, lang):
    # Collapse whitespace before matching.  A caption or a citation that
    # wraps across lines then reads as one string, which matters for the
    # lookbehind that separates a main-text table from a Supplementary one:/n    # with the newline intact, 'Supplementary\\nTable 2' slipped past the
    # lookbehind and was counted as a citation of main-text Table II, which
    # reported a three-page float gap that did not exist.
    P = [re.sub(r"\s+", " ", page) for page in pages(path)]
    # Citations are read in reading order, not in layout order; see pages().
    R = [re.sub(r"\s+", " ", page) for page in pages(path, layout=False)]
    cap, ref = {}, {}
    if lang == "en":
        # A citation names the float in lower-case ("Fig. 1b", "Table III");
        # the caption is "TABLE III" / "Fig. 1." and is collected separately,
        # so the citation pattern here has to accept both numeral systems.
        fig_re = re.compile(r"(?<!Supplementary )(?:Fig\.|Figure)\s*(\d+)(?!\d)")
        # The IEEE Access build numbers main-text tables in Arabic; the earlier
        # pattern accepted Roman only and therefore saw no citation for any
        # table, which is a pass bought by seeing nothing.  Both numeral
        # systems are accepted, and the supplement prefix is excluded so that a
        # pointer to "Supplementary Table 18" is not read as a citation of
        # main-text Table 18.
        tab_re = re.compile(r"(?<!Supplementary )\bTable\s+([IVX]+|\d+)(?![\dIVX])")
    else:
        fig_re = re.compile(r"图\s*(\d+)(?!\d)(?!\.)")
        tab_re = re.compile(r"(?<!补充材料)(?<!材料)表\s*(\d+)(?!\d)(?!\.)")
    for i, pg in enumerate(P, 1):
        for k in captions_in(pg, lang):
            cap.setdefault(k, i)
    for i, pg in enumerate(R, 1):
        for m in fig_re.finditer(pg):
            ref.setdefault(("Figure", int(m.group(1))), i)
        for m in tab_re.finditer(pg):
            n = m.group(1)
            ref.setdefault(("Table", int(n) if n.isdigit() else roman_to_int(n)), i)
    return cap, ref, len(P)


def judge(cap, ref, classes):
    """Return the offending floats as (kind, num, class, first, printed, gap).

    Kept separate from the PDF reading so the rule itself can be fed a known-bad
    case in test_gate_falsification.py.
    """
    bad = []
    for k in sorted(cap):
        cls = classes.get(k, "single")
        r = ref.get(k)
        if r is None:
            bad.append((k[0], k[1], cls, None, cap[k], None))
            continue
        gap = cap[k] - r
        if abs(gap) > MAX_GAP[cls]:
            bad.append((k[0], k[1], cls, r, cap[k], gap))
    return bad


def main():
    problems = 0
    for lang, name in (("en", "paper/en/main.pdf"), ("cn", "paper/cn/main.pdf")):
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            print("[FAIL] %s missing" % name)
            problems += 1
            continue
        cap, ref, npages = measure(path, lang)
        classes = float_classes(lang)
        print("=== %s: %d pages, %d floats" % (name, npages, len(cap)))
        print("  %-7s %-4s %-6s %-9s %-8s %s"
              % ("kind", "num", "class", "firstRef", "printed", "gap"))
        offenders = {(o[0], o[1]): o for o in judge(cap, ref, classes)}
        for k in sorted(cap, key=lambda x: (x[0], x[1])):
            r = ref.get(k)
            cls = classes.get(k, "single")
            lim = MAX_GAP[cls]
            if r is None:
                print("  %-7s %-4d %-6s %-9s %-8d %s"
                      % (k[0], k[1], cls, "none", cap[k], "never cited"))
                continue
            gap = cap[k] - r
            flag = "   <-- beyond %d page(s)" % lim if (k[0], k[1]) in offenders else ""
            print("  %-7s %-4d %-6s %-9d %-8d %+d%s"
                  % (k[0], k[1], cls, r, cap[k], gap, flag))
        problems += len(offenders)
    if problems:
        print("\nFloat placement gate: %d problem(s)" % problems)
        return 1
    print("\nFloat placement gate: every float is cited within one page of "
          "where it is printed (two for full-width floats, which in a "
          "single-column manuscript means all of them)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
