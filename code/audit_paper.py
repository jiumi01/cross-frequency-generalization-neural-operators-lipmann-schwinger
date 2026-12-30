# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""Independent audit of the manuscript deliverables.

Checks performed
  1. no unresolved placeholders in either manuscript
  2. the on-disk gen_macros.tex equals a freshly regenerated one (catches any
     hand edit of a generated number)
  3. every \\label has a \\ref and vice versa
  4. every \\cite key exists in refs.bib, and every bib entry is cited
  5. the headline macros are re-derived INDEPENDENTLY from results/eval_*.json
     with plain numpy, i.e. not through the generator that wrote them
  6. the compiled PDFs: page count, embedded fonts, and text extraction
  7. the reference list: every preprint says so, every .bib note reaches the
     page, and no cited preprint has been withdrawn at arXiv

Exit code is non-zero if any hard check fails.
"""
import os
import re
import sys
import glob
import json
import argparse
import subprocess

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import make_results_tex as G
import make_bib_tex as B
from check_arxiv_status import arxiv_id, RECORD
from check_ref_publication import RECORD as PUB_RECORD

FAIL = []


def ok(msg):
    print("  [ok]   " + msg)


def bad(msg):
    FAIL.append(msg)
    print("  [FAIL] " + msg)


def warn(msg):
    print("  [warn] " + msg)


# ---------------------------------------------------------------------------
def check_placeholders(path):
    txt = open(path, encoding="utf-8").read()
    hits = re.findall(r"\\tbd\{[^}]*\}", txt)
    hits += re.findall(r"\bTODO\b|\bFIXME\b|\?\?+", txt)
    if hits:
        bad("%s: %d unresolved placeholders: %s"
            % (os.path.basename(path), len(hits), hits[:6]))
    else:
        ok("%s: no placeholders" % os.path.basename(path))


def check_macros_fresh(lang, folder):
    disk = os.path.join(folder, "gen_macros.tex")
    if not os.path.exists(disk):
        bad("%s: gen_macros.tex missing" % lang); return
    on_disk, _ = G.build(lang)
    if on_disk is None:
        bad("%s: generator produced nothing" % lang); return
    if on_disk.strip() == open(disk, encoding="utf-8").read().strip():
        ok("%s: gen_macros.tex is byte-identical to a fresh run" % lang)
    else:
        bad("%s: gen_macros.tex DIFFERS from a fresh run (hand-edited?)" % lang)


def check_macros_resolved(folder):
    """Every macro the prose actually uses must have resolved to a number.

    The generator emits `\\newcommand{\\X}{--}` as a fallback when the run it
    needs has not been evaluated yet.  That is fine while the grid is still
    running, but a `--` reaching the PDF is a visible defect, so any fallback
    that the manuscript *uses* is a hard failure.  Macros that nobody cites are
    ignored, which keeps genuinely optional quantities from blocking delivery.
    """
    disk = os.path.join(folder, "gen_macros.tex")
    main = os.path.join(folder, "main.tex")
    if not (os.path.exists(disk) and os.path.exists(main)):
        return
    # Match the fallback however it is braced: `{--}` and `{{--}}` are the same
    # defect, but a literal `}{--}` search only sees the first.  (One generator
    # path used to emit the double-braced form, which printed a stray en-dash
    # into the PDF while every gate reported "all macros resolved".)
    macro_val = re.findall(r"\\newcommand\{\\(\w+)\}\{(.+?)\}\s*$",
                           open(disk, encoding="utf-8").read(), re.M)
    fallback = {name for name, val in macro_val
                if re.sub(r"[{}]", "", val).strip() == "--"}
    if not fallback:
        ok("%s: every macro resolved (no '--' fallbacks)" % os.path.basename(folder))
        return
    used = set(re.findall(r"\\(\w+)", open(main, encoding="utf-8").read()))
    # The tables were split into one file per label and the concatenated
    # gen_results.tex was deliberately deleted.  This line kept reading that
    # deleted name, so from the split onwards the caption text of every
    # generated table was invisible to this gate: a fallback macro cited only
    # inside a table caption would have printed its `--` into the PDF and the
    # audit would still have said "unused fallback macro(s)".  Read the split
    # files.
    for g in sorted(glob.glob(os.path.join(folder, "gen_tab_*.tex"))):
        used |= set(re.findall(r"\\(\w+)", open(g, encoding="utf-8").read()))
    live = sorted(fallback & used)
    if live:
        bad("%s: %d macro(s) still at the '--' fallback but cited in the text: %s"
            % (os.path.basename(folder), len(live), live[:8]))
    else:
        ok("%s: %d unused fallback macro(s), none cited in the text"
           % (os.path.basename(folder), len(fallback)))


def check_macro_names(folder):
    """A macro name may not contain a digit, and no name may repeat.

    TeX ends a control word at the first non-letter, so
    ``\\newcommand{\\ResP50}{...}`` silently defines ``\\ResP`` and leaves a
    literal ``50`` behind.  Observed 2026-10-12: that produced a hard
    ``Missing \\begin{document}`` in the preamble while every other gate stayed
    green, because no gate had ever looked at the *name*.  Duplicate definitions
    are the mirror-image failure: the later one wins and the earlier value is
    silently dropped.
    """
    disk = os.path.join(folder, "gen_macros.tex")
    if not os.path.exists(disk):
        return
    names = re.findall(r"\\newcommand\{\\(\w+)\}", open(disk, encoding="utf-8").read())
    withdigits = sorted({n for n in names if any(c.isdigit() for c in n)})
    if withdigits:
        bad("%s: macro name(s) contain a digit, so TeX defines the truncated "
            "name instead: %s" % (os.path.basename(folder), withdigits[:6]))
    seen, dup = set(), set()
    for n in names:
        if n in seen:
            dup.add(n)
        seen.add(n)
    if dup:
        bad("%s: macro(s) defined more than once (the last silently wins): %s"
            % (os.path.basename(folder), sorted(dup)[:6]))
    if not withdigits and not dup:
        ok("%s: %d macro names are digit-free and unique"
           % (os.path.basename(folder), len(names)))


def expand_inputs(tex):
    """Read a .tex file with \\input{...} pulled in from the same folder.

    Labels and tables live in the auto-generated gen_tab_*.tex files, which the
    manuscript pulls in from the body; auditing main.tex alone would report
    every \\ref{tab:...} as dangling.
    """
    path = tex
    seen = set()
    out = []
    for line in open(tex, encoding="utf-8").read().splitlines():
        m = re.match(r"\s*\\input\{([^}]+)\}", line)
        if m:
            cand = m.group(1)
            if not cand.lower().endswith(".tex"):
                cand += ".tex"
            sub = os.path.join(os.path.dirname(tex), cand)
            if os.path.exists(sub) and sub not in seen:
                seen.add(sub)
                out.append(open(sub, encoding="utf-8").read())
                continue
        out.append(line)
    return "\n".join(out), seen


def strip_comments(txt):
    """Drop LaTeX comments so cite lists split across lines parse correctly."""
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", l) for l in txt.splitlines())


def check_selfmath_macros(folder):
    """A macro whose body is already `$...$` must not be wrapped in `$` again.

    Observed 2026-10-12 on `\\ResPsiStorePert`, whose body is
    ``$2.5\\times10^{-8}$``: the manuscript wrote ``$\\ResPsiStorePert$``, which
    expands to ``$$2.5\\times10^{-8}$$``.  Under pdfLaTeX the doubled dollars
    parse as a display-math toggle and the build survives with silently wrong
    spacing; under XeLaTeX the same construct stops at the following CJK
    character with ``Missing $ inserted`` and produces a 3-page PDF.  Neither
    the numeric audit (the number printed is still 2.5e-8) nor the macro-name
    gate can see it, so the check is on the *call site*: any macro emitted with
    a self-delimiting math body may not appear as ``$\\Name$``.
    """
    disk = os.path.join(folder, "gen_macros.tex")
    if not os.path.exists(disk):
        return
    mac = open(disk, encoding="utf-8").read()
    selfmath = re.findall(r"\\newcommand\{\\(\w+)\}\{\s*\$", mac)
    if not selfmath:
        return
    bads = []
    main = os.path.join(folder, "main.tex")
    if os.path.exists(main):
        txt = open(main, encoding="utf-8").read()
        for nm in selfmath:
            for m in re.finditer(r"\$\\" + nm + r"\$", txt):
                bads.append("main.tex:%d $\\%s$"
                            % (txt[:m.start()].count("\n") + 1, nm))
    if bads:
        bad("%s: self-delimiting-math macro double-wrapped in '$': %s"
            % (os.path.basename(folder), bads[:6]))
    else:
        ok("%s: %d self-delimiting-math macro(s), none double-wrapped"
           % (os.path.basename(folder), len(selfmath)))


def check_labels(tex):
    txt, extra = expand_inputs(tex)
    # Macro definitions are code: `\newcommand{\secref}[1]{Sec.~\ref{#1}}`
    # has a \ref whose argument is the placeholder #1, not a label, and a
    # gate that reads it as one reports a broken reference for a reference
    # that is generated correctly.  Same strip as lint_style uses; the
    # rendered prose is audited separately.
    txt = "\n".join("" if re.match(
        r"\s*\\(?:newcommand|renewcommand|providecommand|def|let|gdef|edef)\b",
        line) else line for line in txt.split("\n"))
    # A *list*, not a set: a label defined twice is invisible to a set, and
    # LaTeX silently resolves every \\ref to the LAST definition.  That is not
    # hypothetical -- \\label{sec:disc} was attached both to the discriminator
    # subsection and, one edit later, to the Discussion section, so four
    # cross-references rendered the Discussion's number while pointing at the
    # discriminators, and the set-based check reported "all refs resolve".
    lab_list = re.findall(r"\\label\{([^}]*)\}", txt)
    labels = set(lab_list)
    dup = sorted({l for l in lab_list if lab_list.count(l) > 1})
    refs = set()
    for m in re.findall(r"\\(?:ref|eqref|autoref)\{([^}]*)\}", txt):
        refs.update(m.split(","))
    miss = sorted(r for r in refs if r not in labels)
    unref = sorted(l for l in labels if l not in refs)
    if miss:
        bad("%s: \\ref with no \\label: %s" % (os.path.basename(tex), miss))
    elif dup:
        bad("%s: \\label defined more than once: %s" % (os.path.basename(tex), dup))
    else:
        ok("%s: all %d refs resolve (%d labels, %d from \\input files)"
           % (os.path.basename(tex), len(refs), len(labels), len(extra)))
    if unref:
        warn("%s: labels never referenced: %s" % (os.path.basename(tex), unref))
    return labels, refs


def check_bib(tex, bib):
    txt = strip_comments(open(tex, encoding="utf-8").read())
    keys_cited = set()
    for m in re.findall(r"\\cite[a-z]*\*?\{([^}]*)\}", txt):
        keys_cited.update(k.strip() for k in m.split(",") if k.strip())
    bibtxt = open(bib, encoding="utf-8").read()
    keys_bib = set(re.findall(r"@\w+\{([^,]+),", bibtxt))
    miss = sorted(keys_cited - keys_bib)
    unused = sorted(keys_bib - keys_cited)
    if miss:
        bad("%s: cited but not in bib: %s" % (os.path.basename(tex), miss))
    else:
        ok("%s: all %d citations present in refs.bib" % (os.path.basename(tex),
                                                         len(keys_cited)))
    if unused:
        warn("%s: bib entries never cited: %s" % (os.path.basename(tex), unused))
    # duplicate keys
    allk = re.findall(r"@\w+\{([^,]+),", bibtxt)
    dup = sorted({k for k in allk if allk.count(k) > 1})
    if dup:
        bad("%s: duplicate bib keys: %s" % (os.path.basename(bib), dup))
    return keys_bib


def check_bib_inline_tex(folder):
    """Class gate: no text-mode TeX special survives into the rendered list.

    The reference list is generated, so every character that is special in
    LaTeX text mode has to be escaped by the *renderer*, not by the .bib file:
    the .bib must stay valid BibTeX (a `_` is legal there), and the escaping is
    a property of the output.  A repository URL containing an underscore
    (`.../reverse_time_migration`) reached a real build as a hard
    "Missing $ inserted" that produced no PDF at all, which is why this
    assertion is about the class -- text-mode specials anywhere in a generated
    entry -- rather than about that one URL.  Math mode and escaped forms are
    removed first, because both make the characters legitimate.
    """
    p = os.path.join(folder, "gen_bib.tex")
    if not os.path.exists(p):
        bad("%s: gen_bib.tex missing" % folder)
        return
    hits = 0
    for i, line in enumerate(open(p, encoding="utf-8"), 1):
        if line.lstrip().startswith("%"):
            continue
        body = re.sub(r"\$[^$]*\$", "", line)
        for esc in ("\\_", "\\&", "\\%", "\\#", "\\textbackslash{}"):
            body = body.replace(esc, "")
        for ch, why in (("_", "subscript"), ("&", "alignment"),
                        ("#", "parameter"), ("%", "comment")):
            if ch in body:
                hits += 1
                bad("%s gen_bib.tex:%d has a bare %r, a %s character in text "
                    "mode; the renderer must escape it"
                    % (os.path.basename(folder), i, ch, why))
    if not hits:
        ok("%s: the rendered reference list carries no unescaped text-mode "
           "special" % os.path.basename(folder))
    bib_locators(folder)


# Entries whose venue issues no DOI and that have no preprint: a 1991 EAGE
# abstract volume, an APS meeting abstract, and two GitHub-hosted data sets.
# Each is listed with the reason, so the exception cannot be widened silently
# by adding a key without one.
NO_LOCATOR_OK = {
    "bourgeois1991marmousi": "EAGE abstract volume, 1991, no DOI",
    "millet2024acoustic": "APS DFD meeting abstract, no DOI or preprint",
    "mlamoureuxMarmousi": "GitHub data set, URL is the locator",
    "shenyaojinMarmousi": "GitHub data set, URL is the locator",
    "ray2026extrapolate": "MathAI 2026 oral (OpenReview), no DOI or preprint",
}


def bib_locators(folder):
    """Every reference must carry a DOI or an arXiv number.

    MDPI production asks for the DOI of every entry it can resolve, and the
    entries that lack one here are the proceedings papers, whose arXiv number
    is their only persistent locator.  The renderer used to drop that field
    (see make_bib_tex.render), so six references printed as "In Proceedings;
    2024." with nothing to find them by.  Checking the rendered file rather
    than the .bib is what catches a renderer that ignores a field it has.
    """
    p = os.path.join(folder, "gen_bib.tex")
    if not os.path.exists(p):
        return
    txt = open(p, encoding="utf-8").read()
    items = re.split(r"\\bibitem\{", txt)[1:]
    missing = []
    for it in items:
        key = it.split("}", 1)[0]
        body = it.split("}", 1)[1] if "}" in it else ""
        if "doi.org/" in body or re.search(r"(arXiv|arxiv):\s*\d", body):
            continue
        if key in NO_LOCATOR_OK:
            continue
        missing.append(key)
    if missing:
        for k in missing:
            bad("%s: reference %r has neither a DOI nor an arXiv number"
                % (os.path.basename(folder), k))
    else:
        ok("%s: every reference carries a DOI or an arXiv number "
           "(%d entries, %d documented exceptions)"
           % (os.path.basename(folder), len(items), len(NO_LOCATOR_OK)))


# ---------------------------------------------------------------------------
# Entries that have no DOI and whose venue is not a proceedings volume have to
# say so in the printed list, or the reader cannot tell an oral from a paper.
# One token per key, asserted against the rendered entry.
NO_LOCATOR_DISCLOSURE = {
    "bourgeois1991marmousi": "The Marmousi Experience",
    "millet2024acoustic": "Meeting Abstracts",
    "mlamoureuxMarmousi": "github.com/mlamoureux/Marmousi",
    "shenyaojinMarmousi": "github.com/shenyaojin",
    "ray2026extrapolate": "no proceedings volume",
}


def bib_publication_kind(folder):
    """Class gate: the printed entry says what kind of publication it is.

    Three ways an entry can lose that information, all present in this list on
    2026-11-03:
      * a preprint rendered without the word "Preprint" -- the APEX entry, the
        only one of ten that a reader could not tell apart from a report;
      * an `inproceedings` whose .bib `note` the renderer dropped, so an oral
        with no proceedings volume printed as "In <conference>; 2026.";
      * an entry with neither a DOI nor an arXiv number, whose exception is
        documented in this file but never reached the page.

    Each rule is stated over a class, so the next entry of the same shape is
    caught without anyone remembering this file exists.
    """
    bib = {e["key"]: e for e in B.parse_bib(
        open(os.path.join(folder, "refs.bib"), encoding="utf-8").read())}
    p = os.path.join(folder, "gen_bib.tex")
    if not os.path.exists(p):
        bad("%s: gen_bib.tex missing" % folder)
        return
    body = {}
    for it in re.split(r"\\bibitem\{", open(p, encoding="utf-8").read())[1:]:
        key, rest = it.split("}", 1)
        body[key] = " ".join(rest.split())

    n_pre, n_note = 0, 0
    for key, e in bib.items():
        if key not in body:
            continue
        txt = body[key]
        preprint_only = (e.get("journal", "").lower().startswith("arxiv")
                         or (e["type"] == "misc" and e.get("eprint")))
        if preprint_only:
            n_pre += 1
            if "Preprint" not in txt:
                bad("%s: %r is a preprint but the entry does not say so"
                    % (os.path.basename(folder), key))
        note = e.get("note", "")
        if note:
            n_note += 1
            if " ".join(note.split()) not in txt:
                bad("%s: the .bib note of %r (%r) is missing from the entry"
                    % (os.path.basename(folder), key, note))
        tok = NO_LOCATOR_DISCLOSURE.get(key)
        if tok and tok not in txt:
            bad("%s: %r has no DOI and no arXiv number; the entry has to "
                "disclose why (%r missing)"
                % (os.path.basename(folder), key, tok))
    ok("%s: %d preprints labelled, %d notes carried into the list"
       % (os.path.basename(folder), n_pre, n_note))


def bib_status_record(folder, max_age_days=180):
    """Offline twin of check_arxiv_status.py: the record must exist and be clean.

    The network question is asked by that script; here it is only read.  A
    withdrawn preprint is a hard failure: arXiv serves the withdrawal notice
    and no PDF, so the reader cannot run the work that is being cited.  A stale
    record is a warning -- the answer does not change often, but it does change.
    """
    if not os.path.exists(RECORD):
        bad("%s: no preprint status record; run "
            "`python code/check_arxiv_status.py`" % os.path.basename(folder))
        return
    rec = json.load(open(RECORD, encoding="utf-8"))
    rows = {r["key"]: r for r in rec.get("entries", [])}
    bib = B.parse_bib(open(os.path.join(folder, "refs.bib"),
                           encoding="utf-8").read())
    keys = [(e["key"], arxiv_id(e)) for e in bib if arxiv_id(e)]
    miss, dead = [], []
    for key, aid in keys:
        r = rows.get(key)
        if r is None or r.get("arxiv") != aid:
            miss.append(key)
        elif r.get("status") != "live":
            dead.append("%s (%s)" % (key, r.get("status")))
        elif not r.get("title_match"):
            bad("%s: arXiv:%s resolves to a different paper than %r"
                % (os.path.basename(folder), aid, key))
    if miss:
        bad("%s: no status record for %s" % (os.path.basename(folder), miss))
    if dead:
        bad("%s: preprint no longer citable: %s"
            % (os.path.basename(folder), ", ".join(dead)))
    # A record older than the window is a warning, not a failure: the audit is
    # offline, and refusing to build because a date aged would just get the
    # gate switched off.
    import datetime
    try:
        age = (datetime.date.today()
               - datetime.date.fromisoformat(rec.get("checked", ""))).days
    except ValueError:
        age = None
    if age is None:
        warn("%s: preprint status record has no usable date" %
             os.path.basename(folder))
    elif age > max_age_days:
        warn("%s: preprint status record is %d days old; re-run "
             "`python code/check_arxiv_status.py`" %
             (os.path.basename(folder), age))
    if not miss and not dead:
        ok("%s: %d preprints live at arXiv as of %s"
           % (os.path.basename(folder), len(keys), rec.get("checked", "?")))


def bib_publication_form(folder, max_age_days=180):
    """Offline twin of check_ref_publication.py: three rules, stated as a gate.

    The author's rules (2026-11-03): a work that has appeared is cited in its
    published version; a withdrawn work is not cited; a work with no exact
    locator is not cited.  The first rule is the one no reading of the .bib can
    enforce, because the .bib records what the authors believed on the day they
    wrote the entry -- `li2022pfno` sat there as arXiv:2209.12340 for two years
    after it had become IEEE TGRS 61:1-18.

    A key present in the .bib but absent from the record is also a failure: it
    means an entry was added after the last refresh, so nobody has asked
    whether it is published, withdrawn or unlocatable.
    """
    if not os.path.exists(PUB_RECORD):
        bad("%s: no publication record; run "
            "`python code/check_ref_publication.py`" % os.path.basename(folder))
        return
    import datetime
    rec = json.load(open(PUB_RECORD, encoding="utf-8"))
    rows = {r["key"]: r for r in rec.get("entries", [])}
    bib = {e["key"] for e in B.parse_bib(
        open(os.path.join(folder, "refs.bib"), encoding="utf-8").read())}

    unasked = sorted(bib - set(rows))
    if unasked:
        bad("%s: %d entries have never been checked for a published version: "
            "%s" % (os.path.basename(folder), len(unasked), unasked))
    stale = sorted(set(rows) - bib)
    if stale:
        warn("%s: the publication record still lists dropped entries: %s"
             % (os.path.basename(folder), stale))

    broken = [r for k, r in rows.items()
              if k in bib and r.get("verdict") != "ok"]
    for r in broken:
        bad("%s: %r is not cited in a citable form [%s] %s"
            % (os.path.basename(folder), r["key"], r["verdict"],
               r.get("detail", "")))
    try:
        age = (datetime.date.today()
               - datetime.date.fromisoformat(rec.get("checked", ""))).days
    except ValueError:
        age = None
    if age is not None and age > max_age_days:
        warn("%s: publication record is %d days old; re-run "
             "`python code/check_ref_publication.py`"
             % (os.path.basename(folder), age))
    if not broken and not unasked:
        ok("%s: %d entries cited in published or exactly locatable form as of %s"
           % (os.path.basename(folder), len(bib), rec.get("checked", "?")))


# ---------------------------------------------------------------------------
def rederive():
    """Recompute the headline numbers from the raw eval JSONs with plain numpy."""
    ev = {}
    for p in sorted(glob.glob(os.path.join(C.RES, "eval_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        ev[d["name"]] = d

    def edge_of(rec):
        """Upper end of the arm's training band, read off its cache name.

        Written here rather than imported so this re-derivation does not go
        through the generator it is auditing; the rule itself is the one the
        generator documents (`train_b025_2` -> 2, otherwise the default band).
        """
        base = os.path.basename(str(rec.get("train_data", "")).replace("\\", "/"))
        m = re.search(r"_b\d+_(\d+(?:\.\d+)?)$", base)
        return float(m.group(1)) if m else float(C.F_TRAIN[1])

    def arm(vmax):
        tag = "a%03d" % int(round(vmax * 100))
        names = sorted(n for n in ev if n.startswith("main_fno_%s_" % tag)
                         and "_cl" not in n)
        if not names:
            return None
        F = np.array([r["f"] for r in ev[names[0]]["sweep"]["%.2f" % vmax]])
        M = np.mean([[r["mean"] for r in ev[n]["sweep"]["%.2f" % vmax]]
                     for n in names], axis=0)
        # The in-band level the caption defines: per seed, the mean of that
        # seed's curve at the in-band NODES, then the mean across seeds.  The
        # stored `in_band` field is a different statistic -- it pools every
        # media x node sample into one number -- and reading it here made this
        # audit report 0.016 where the manuscript prints 0.018, a disagreement
        # that was in the instrument, not in the table.  Both are computed so
        # that the gap stays visible instead of being silently reconciled.
        per_seed = []
        pooled = []
        for n in names:
            rows = ev[n]["sweep"]["%.2f" % vmax]
            e = edge_of(ev[n])
            v = [r["mean"] for r in rows if r["f"] <= e + 1e-9]
            if v:
                per_seed.append(float(np.mean(v)))
            pooled += [r["mean"] for r in ev[n]["in_band"]
                       if abs(r["vmax"] - vmax) < 1e-6]
        ib = float(np.mean(per_seed))
        ib_pooled = float(np.mean(pooled)) if pooled else float("nan")
        plateau = float(np.mean(M[F >= 6]))
        e4 = float(M[np.isclose(F, 4.0)][0])
        e5 = float(M[np.isclose(F, 5.0)][0])
        cliff = e5 / e4
        m = F > 4.0
        x, y = np.log(F[m] / 4.0), np.log(M[m])
        A = np.vstack([x, np.ones_like(x)]).T
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        yh = A @ coef
        r2 = 1 - ((y - yh) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30)
        return dict(n_seeds=len(names), inband=ib, inband_pooled=ib_pooled,
                    plateau=plateau,
                    e4=e4, cliff=cliff, alpha=float(coef[0]), r2=float(r2),
                    # two-point slope at the band edge: the exponent the same
                    # data give when the fit is confined to the rise
                    edge_alpha=float(np.log(cliff) / np.log(5.0 / 4.0)),
                    edge_ratio=e4 / plateau if plateau else np.nan)

    arms = {v: arm(v) for v in C.VMAX_LIST}
    arms = {k: v for k, v in arms.items() if v}
    if not arms:
        return None
    # Same inclusion rule the generator applies, re-implemented here: the RATIO
    # eps(5)/eps(4) is only identifiable when the band-edge error is at most half
    # the plateau.  At strong contrast eps(4) is already at plateau level, so the
    # boundary exists but no ratio-based cliff does.
    cliffs = [v["cliff"] for k, v in arms.items()
              if np.isfinite(v["cliff"]) and v["e4"] < 0.5 * v["plateau"]]
    alphas = [v["alpha"] for v in arms.values() if np.isfinite(v["alpha"])]
    rises = [v["edge_ratio"] for v in arms.values() if np.isfinite(v["edge_ratio"])]
    edges = [v["edge_alpha"] for v in arms.values()
             if np.isfinite(v["edge_alpha"])]
    return dict(
        arms=arms,
        InBandLo="%.3f" % min(v["inband"] for v in arms.values()),
        InBandHi="%.3f" % max(v["inband"] for v in arms.values()),
        PlateauLo="%.3f" % min(v["plateau"] for v in arms.values()),
        PlateauHi="%.3f" % max(v["plateau"] for v in arms.values()),
        CliffLo="%.2f" % min(cliffs), CliffHi="%.2f" % max(cliffs),
        AlphaLo="%.2f" % min(alphas), AlphaHi="%.2f" % max(alphas),
        AlphaEdge="%.1f" % max(edges),
        RiseLo="%.2f" % min(rises), RiseHi="%.2f" % max(rises),
    )


def check_rederived(folder):
    got = rederive()
    if got is None:
        bad("no eval data to audit"); return
    txt = open(os.path.join(folder, "gen_macros.tex"), encoding="utf-8").read()
    have = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", txt))
    print("    arm table (re-derived):")
    for k in sorted(got["arms"]):
        a = got["arms"][k]
        print("      v=%.2f  seeds=%d  in=%.3f (pooled field %.3f)  plateau=%.3f  "
              "r=%.2f  alpha=%.2f (R2=%.2f)"
              % (k, a["n_seeds"], a["inband"], a["inband_pooled"], a["plateau"],
                 a["cliff"], a["alpha"], a["r2"]))
    for k in ("InBandLo", "InBandHi", "PlateauLo", "PlateauHi", "CliffLo",
              "CliffHi", "AlphaLo", "AlphaHi", "AlphaEdge", "RiseLo", "RiseHi"):
        if k not in have:
            bad("macro \\%s missing" % k); continue
        if have[k] == got[k]:
            ok("\\%s = %s (matches independent recomputation)" % (k, have[k]))
        else:
            bad("\\%s = %s on disk but independently recomputed %s"
                % (k, have[k], got[k]))


def _check_main_scatter_gridconv(folder, n_fail0):
    """Audit main-text tab:scatter (16 cells) against generic gridcheck JSONs."""
    mp = os.path.join(folder, "main.tex")
    mraw = open(mp, encoding="utf-8").read() if os.path.exists(mp) else ""
    sblk = _si_table_text(mraw, "label{tab:scatter}", folder)
    if sblk is None:
        bad("grid-convergence table missing: neither SI grid table nor main "
            "tab:scatter is included by main.tex")
        return
    want = {}
    for vm, tag in (("0.25", "025"), ("1.00", "100")):
        d = json.load(open(os.path.join(
            C.RES, "resubmit_gridcheck_generic_v%s.json" % tag), encoding="utf-8"))
        rows = d["rows"]
        for meth in ("block|block", "point|stride"):
            vals = []
            for fv in (4, 12):
                r = [x for x in rows if int(x["f"]) == fv]
                if len(r) != 1:
                    bad("gridcheck v%s f=%d row count != 1" % (tag, fv))
                    return
                for q in ("psi", "u"):
                    vals.append("%.4f" % r[0]["cells"][meth + "|" + q]["d64v256"])
            want[(vm, meth)] = vals
    got = {k: [] for k in want}
    for head, nums in _numeric_rows(sblk):
        if head in ("0.25", "1.00") and len(nums) == 4:
            bucket = "block|block" if not got[(head, "block|block")] else "point|stride"
            got[(head, bucket)] = nums
    n_checked = 0
    for key, wvals in want.items():
        gvals = got[key]
        if len(gvals) != 4:
            bad("main tab:scatter row %s missing or has %d numeric cells"
                % (key, len(gvals)))
            continue
        for cell, w in zip(gvals, wvals):
            n_checked += 1
            if cell != w:
                bad("main tab:scatter %s prints %s, record gives %s"
                    % (key, cell, w))
    if n_checked != 16:
        bad("main tab:scatter: checked %d of 16 cells" % n_checked)
    if len(FAIL) == n_fail0:
        ok("Main grid-difference table tab:scatter: %d printed cells match "
           "the generic gridcheck records" % n_checked)


# ---------------------------------------------------------------------------
def _si_expand_inputs(txt, folder, depth=0):
    """Inline \\input{...} so labels in si_tab_*.tex are visible to table gates."""
    if depth >= 6 or folder is None:
        return txt
    pat = re.compile(r"\\input\{([^}]+)\}")

    def _sub(m):
        name = m.group(1).strip()
        for cand in (os.path.join(folder, name),
                     os.path.join(folder, name + ".tex")):
            if os.path.isfile(cand):
                sub = open(cand, encoding="utf-8").read()
                return _si_expand_inputs(sub, folder, depth + 1)
        return m.group(0)

    new = pat.sub(_sub, txt)
    return new if new == txt else _si_expand_inputs(new, folder, depth + 1)


def _si_table_text(txt, label, folder=None):
    """Body of the SI table float carrying `label`, ending at the closing float.

    Handles both table and table* environments and labels placed inside
    \\input{...} files (V153 split/merged SI tables).  Used by the
    grid-convergence cell audit, which compares printed cells against
    results/*.json records independently of the generator.
    """
    txt = _si_expand_inputs(txt, folder)
    i = txt.find(label)
    if i < 0:
        return None
    ends = []
    for tok in ("\\end{table}", "\\end{table*}"):
        j = txt.find(tok, i)
        if j >= 0:
            ends.append((j, len(tok)))
    j, ln = min(ends) if ends else (len(txt), 0)
    return txt[i:j + ln]


def _numeric_rows(block):
    """(first cell, [numbers]) for every tabular row that starts with a cell."""
    rows = []
    for ln in block.splitlines():
        if "&" not in ln or "\\midrule" in ln or "\\toprule" in ln:
            continue
        cells = [c.strip() for c in ln.rstrip("\\").split("&")]
        nums = []
        for c in cells[1:]:
            c = c.replace("$", "").strip()
            m = re.fullmatch(r"[-+]?\d+\.\d+", c)
            if m:
                nums.append(c)
            elif re.fullmatch(r"[-+]?\d+", c):
                nums.append(c)
        head = cells[0].replace("$", "").strip()
        rows.append((head, nums))
    return rows


def check_si_gridconv(folder):
    """Recompute all 43 audited SI grid-convergence cells from results/*.json.

    Compatible with both the legacy tab:si_gridconv float and the V153 merged
    tab:gridthree float (which lives in \\input{si_tab_gridthree.tex}).  Panels
    are identified by row signatures rather than positional index so extra
    merged sub-panels cannot shift the audit onto the wrong tabular.
    """
    n_fail0 = len(FAIL)
    si = os.path.join(folder, "SI_main.tex")
    if not os.path.exists(si):
        bad("SI_main.tex missing"); return
    raw = open(si, encoding="utf-8").read()
    blk = (_si_table_text(raw, "label{tab:si_gridconv}", folder)
           or _si_table_text(raw, "label{tab:gridthree}", folder))
    if blk is None:
        # V154 removed the SI grid-convergence table; the main text's Table 2
        # (tab:scatter) is then the only surviving grid-difference table and
        # must itself be audited, or the gate fails closed when absent.
        _check_main_scatter_gridconv(folder, n_fail0)
        return
    tabs = [p.split("\\end{tabular}")[0]
            for p in blk.split("\\begin{tabular}")[1:]]

    ref = json.load(open(os.path.join(C.RES, "grid_conv_ref.json"),
                         encoding="utf-8"))
    ref256 = json.load(open(os.path.join(C.RES, "grid_conv_256.json"),
                            encoding="utf-8"))
    model = json.load(open(os.path.join(C.RES, "grid_conv_model.json"),
                           encoding="utf-8"))
    e128 = json.load(open(os.path.join(C.RES, "gridconv",
                                       "eval_main_fno_a025_128_s0.json"),
                          encoding="utf-8"))

    want = {}
    for vmax, rows in ref["rows"].items():
        if vmax == "verify_256":
            continue
        want[float(vmax)] = {r["f"]: "%.3f" % r["mean"] for r in rows}
    w256 = {r["f"]: ("%.3f" % r["delta_64_vs_128"], "%.3f" % r["delta_128_vs_256"])
            for r in ref256["rows"]}
    freqs = (4.0, 4.25, 4.5, 6.0, 8.0, 12.0)
    rows_m = model["res"]["main_fno_a025_s0"]["rows"]
    want_b = [["%.3f" % r["eps_64"] for r in rows_m if r["f"] in freqs],
              ["%.3f" % r["eps_128in"] for r in rows_m if r["f"] in freqs],
              ["%.3f" % r["mean"] for r in e128["rows"] if r["f"] in freqs]]

    def n_a_rows(tb):
        out = []
        for h, n in _numeric_rows(tb):
            try:
                v = float(h)
            except ValueError:
                continue
            if v in want and len(n) == 3:
                out.append((v, n))
        return out

    def n_b256_rows(tb):
        out = []
        for h, n in _numeric_rows(tb):
            m = re.match(r"([\d.]+)", h)
            if m and float(m.group(1)) in w256 and len(n) == 2:
                out.append((float(m.group(1)), n))
        return out

    def n_fno_rows(tb):
        return [(h, n) for h, n in _numeric_rows(tb)
                if len(n) == 6 and ("\\varepsilon" in h or "\\epsilon" in h)]

    a_tabs = [t for t in tabs if len(n_a_rows(t)) == 5]
    b_tabs = [t for t in tabs if len(n_b256_rows(t)) == 5]
    m_tabs = [t for t in tabs if len(n_fno_rows(t)) == 3]
    if not (len(a_tabs) == len(b_tabs) == len(m_tabs) == 1):
        bad("SI grid-convergence tabular signatures not unique: "
            "contrast=%d, 256^2=%d, fno=%d (expected 1 each)"
            % (len(a_tabs), len(b_tabs), len(m_tabs)))
        return

    # (a) reference-solution discretization error, 200-media draw
    n_a = 0
    for v, nums in n_a_rows(a_tabs[0]):
        for f, cell in zip((4.0, 8.0, 12.0), nums):
            n_a += 1
            if cell != want[v][f]:
                bad("SI gridconv(a): v=%.2f f=%d prints %s, record gives %s"
                    % (v, f, cell, want[v][f]))
    if n_a != 15:
        bad("SI gridconv(a): checked %d of 15 cells" % n_a)

    # 256^2 systematic check, 8-media draw
    n_b = 0
    for f, nums in n_b256_rows(b_tabs[0]):
        for cell, w in zip(nums, w256[f]):
            n_b += 1
            if cell != w:
                bad("SI gridconv(256^2): f=%.2f prints %s, record gives %s"
                    % (f, cell, w))
    if n_b != 10:
        bad("SI gridconv(256^2): checked %d of 10 cells" % n_b)

    # FNO error curves: rows 1-2 on the convergence draw, row 3 on test draw
    got_b = n_fno_rows(m_tabs[0])
    if len(got_b) != 3:
        bad("SI gridconv(FNO): expected 3 rows of 6, found %d" % len(got_b))
    else:
        for (head, nums), want_row in zip(got_b, want_b):
            for f, cell, w in zip(freqs, nums, want_row):
                if cell != w:
                    bad("SI gridconv(FNO) [%s]: f=%s prints %s, record gives %s"
                        % (head, f, cell, w))
    if len(FAIL) == n_fail0:
        ok("SI grid-convergence table: %d printed cells match the records "
           "(15 contrasts + 10 256^2 + 18 FNO curves)" % (n_a + n_b + 18))


# ---------------------------------------------------------------------------
def check_pdf(pdf):
    if not os.path.exists(pdf):
        bad("%s missing" % os.path.basename(pdf)); return
    size = os.path.getsize(pdf)
    n = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True,
                       encoding="utf-8", errors="backslashreplace")
    pages = "?"
    for ln in (n.stdout or "").splitlines():
        if ln.lower().startswith("pages:"):
            pages = ln.split(":")[1].strip()
    f = subprocess.run(["pdffonts", pdf], capture_output=True, text=True,
                       encoding="utf-8", errors="backslashreplace")
    fonts = [l for l in (f.stdout or "").splitlines()[2:] if l.strip()]
    # pdffonts columns: name  type  encoding  emb  sub  uni  object ID
    notemb = [l for l in fonts
              if len(l.split()) >= 4 and l.split()[3] == "no"]
    t = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True,
                       encoding="utf-8", errors="backslashreplace")
    chars = len((t.stdout or "").strip())
    ok("%s: %d pages, %d fonts, %d extracted chars, %.0f kB"
       % (os.path.basename(pdf), int(pages) if pages.isdigit() else -1,
          len(fonts), chars, size / 1024.0))
    if pages == "?" or int(pages) < 6:
        bad("%s: suspicious page count %s" % (os.path.basename(pdf), pages))
    if notemb:
        warn("%s: %d font rows not fully embedded" % (os.path.basename(pdf),
                                                      len(notemb)))
    if chars < 5000:
        bad("%s: only %d characters extracted (text/encoding problem?)"
            % (os.path.basename(pdf), chars))
    # The rendered text is the only place some defects exist.  A \\siTab{...}
    # whose key the supplement never defines typesets a bold ??: the source
    # contains no "??", no \\ref is involved, and LaTeX logs no warning, so
    # check_placeholders() -- which reads the .tex -- reported clean while the
    # string printed in the delivered Supplementary (Figure S14, a citation of
    # a main-text-only table key).  Likewise "1 seeds": the count travels as a
    # macro and the noun is literal, so the pairing appears only after
    # expansion.  Assert on the extraction, not on the source.
    txt = t.stdout or ""
    ph = len(re.findall(r"\?\?", txt))
    if ph:
        bad("%s: %d unresolved '??' in the rendered text" % (os.path.basename(pdf), ph))
    plural1 = re.findall(r"\b1\s+(?:seeds|epochs|runs|arms|models|samples|draws|"
                         r"passes|replicates|checkpoints|tests)\b", txt)
    if plural1:
        bad("%s: plural noun after the literal 1: %s"
            % (os.path.basename(pdf), sorted(set(plural1))[:4]))


def check_figures(folder):
    """Every figure must have a sane bounding box.

    A degenerate axis (a log scale fed an exact zero, an autoscaled outlier)
    produces a PDF centimetres wide and hundreds of metres tall; LaTeX then
    dies much later with "Dimension too large", far from the cause.
    """
    d = os.path.join(folder, "figs")
    if not os.path.isdir(d):
        bad("%s: figs/ missing" % os.path.basename(folder)); return
    import figures as G
    sizes = G.figure_sizes([d])
    if not sizes:
        bad("%s: no figure PDFs" % os.path.basename(folder)); return
    broke = {k: v for k, v in sizes.items() if v[0] > 1000 or v[1] > 1000}
    tiny = {k: v for k, v in sizes.items() if v[0] < 20 or v[1] < 20}
    if broke:
        bad("%s: degenerate figure bounding boxes: %s"
            % (os.path.basename(folder),
               {k: ("%.0fx%.0f" % v) for k, v in broke.items()}))
    if tiny:
        bad("%s: empty figure bounding boxes: %s"
            % (os.path.basename(folder),
               {k: ("%.0fx%.0f" % v) for k, v in tiny.items()}))
    if not broke and not tiny:
        w = max(v[0] for v in sizes.values())
        h = max(v[1] for v in sizes.values())
        ok("%s: %d figures, largest %.0f x %.0f pt"
           % (os.path.basename(folder), len(sizes), w, h))


def main():
    ap = argparse.ArgumentParser()
    a = ap.parse_args()
    for lang in ("en", "cn"):
        folder = os.path.join(C.ROOT, "paper", lang)
        tex = os.path.join(folder, "main.tex")
        bib = os.path.join(folder, "refs.bib")
        print("\n=== %s ===" % lang)
        check_placeholders(tex)
        check_macros_fresh(lang, folder)
        check_macro_names(folder)
        check_selfmath_macros(folder)
        check_macros_resolved(folder)
        check_labels(tex)
        check_bib(tex, bib)
        check_bib_inline_tex(folder)
        bib_publication_kind(folder)
        bib_status_record(folder)
        bib_publication_form(folder)
        check_figures(folder)
        if lang == "en":
            check_rederived(folder)
            check_si_gridconv(folder)
        # The PDF that matters is the delivered one.  paper/<lang>/main.pdf is
        # a by-product of a local build and went stale once already (29 pages
        # audited against a 42-page delivery), so the submission copy is
        # preferred whenever it exists.
        _delivered = os.path.join(C.ROOT, "submission", "paper_%s" % lang,
                                  "main.pdf")
        check_pdf(_delivered if os.path.exists(_delivered)
                  else os.path.join(folder, "main.pdf"))
        # The supplement is a separate document and was never handed to this
        # check, so its rendered text went unread: the ?? that reached Figure
        # S14 sat in Supplementary.pdf while every gate reported on main.pdf.
        _si = os.path.join(C.ROOT, "submission", "paper_%s" % lang,
                           "SI_main.pdf")
        if os.path.exists(_si):
            check_pdf(_si)
        else:
            bad("%s: SI_main.pdf is missing from the delivered tree" % lang)
    print("\n=== summary ===")
    if FAIL:
        print("  %d FAILURES:" % len(FAIL))
        for f in FAIL:
            print("   - " + f)
        sys.exit(1)
    print("  all hard checks passed")


if __name__ == "__main__":
    main()
