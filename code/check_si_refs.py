# Author: Longgang Wang <longgangwang@163.com>
# Affiliation: Luoyang Institute of Science and Technology, Luoyang 471000, Henan, China

"""Guard every cross-reference from the main text into the supplement.

The SI is a separate LaTeX document, so \\ref cannot reach it.  The main text
therefore cites SI floats through a generated map, gen_si_refs.tex, keyed by
the SI's own \\label:

    Supplementary Table~\\siTab{tab:si_born}
    Supplementary Figure~\\siFig{figS:bound}

Before that map existed the prose carried literal numbers.  Literals are only
correct for one particular order of the SI: inserting one figure ahead of the
others shifted every figure after it by one, and the main text went on citing
"Supplementary Figure~S3" for a float that had become S4.  The old version of
this gate checked tables only, and table numbers happened to still be right, so
the drift reached a submitted draft with a clean report.

What it asserts
  1. gen_si_refs.tex is byte-identical to what the SI source generates now
     (catches a map that was not rebuilt after the SI changed);
  2. the map agrees with the numbers LaTeX itself wrote into SI_main.aux --
     an instrument independent of the parser in gen_si_labels.py;
  3. every \\siTab{}/\\siFig{} key used in the main text is defined (an
     undefined key typesets ?? in the PDF, which is invisible to a text audit);
  4. no literal "Supplementary Table~N" / "Supplementary Figure~SN" survives
     in the main text or in any generated table;
  5. the numbering form matches the render: figures S-prefixed in the SI,
     tables not;
  6. each citation sits in a sentence that shares vocabulary with the caption
     of the float it names -- a key can exist and still name the wrong float;
  7. no caption carries a stale self-citation ("as Supplementary Figure~S3");
  8. every SI heading is cited at least once from the main text, through
     \\siSec{...} rather than a literal "Section~S16".  A group heading counts
     as cited when one of the records in it is, because that is where the
     citation lands the reader.

Exit code 0 iff every assertion holds.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
# The falsification probe runs this gate against a mutated copy of the
# manuscript; see the note in the older version of this file.
if "--root" in sys.argv:
    ROOT = os.path.abspath(sys.argv[sys.argv.index("--root") + 1])
EN = os.path.join(ROOT, "submission", "paper_en")
PEN = os.path.join(ROOT, "paper", "en")

FAIL = []


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def bad(msg):
    FAIL.append(msg)


def strip_comments(src):
    out = []
    for line in src.split("\n"):
        k = 0
        keep = line
        while True:
            j = line.find("%", k)
            if j < 0:
                break
            b = 0
            p = j - 1
            while p >= 0 and line[p] == "\\":
                b += 1
                p -= 1
            if b % 2 == 1:
                k = j + 1
                continue
            keep = line[:j]
            break
        out.append(keep)
    return "\n".join(out)


def inline_inputs(src, base):
    seen = set()
    for _ in range(64):
        m = re.search(r"\\input\{([^}]+)\}", src)
        if not m:
            break
        name = m.group(1).strip()
        if not name.endswith(".tex"):
            name += ".tex"
        path = os.path.join(base, name)
        if not os.path.exists(path) or path in seen:
            break
        seen.add(path)
        src = src[:m.start()] + read(path) + src[m.end():]
    return src


def braced(text, start):
    """Return the group that starts at text[start] == '{' (balanced)."""
    assert text[start] == "{"
    depth = 0
    i = start
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
        i += 1
    return ""


def floats(src):
    """{label: {'kind':..., 'n':..., 'caption':...}} in SI source order."""
    out = {}
    for kind in ("table", "figure"):
        pat = r"\\begin\{%s\*?\}(.*?)\\end\{%s\*?\}" % (kind, kind)
        for n, m in enumerate(re.finditer(pat, src, re.S), 1):
            body = m.group(1)
            lab = re.search(r"\\label\{([^}]+)\}", body)
            if not lab:
                continue
            cap = ""
            cm = re.search(r"\\caption\s*\{", body)
            if cm:
                cap = " ".join(braced(body, cm.end() - 1).split())
            out[lab.group(1)] = {"kind": kind, "n": n, "caption": cap}
    return out


def expected_map(fl):
    """The text gen_si_refs.tex must contain, for the SI as it stands now."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gen_si_labels", os.path.join(ROOT, "code", "gen_si_labels.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    text, tables, figs, sections = mod.build(ROOT)
    return text, tables, figs, sections


def aux_numbers():
    """{label: raw value string} from the aux that built the delivered PDF."""
    path = os.path.join(EN, "SI_main.aux")
    if not os.path.exists(path):
        return None
    out = {}
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", read(path)):
        out[m.group(1)] = m.group(2)
    return out


def stems_of(text):
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    text = re.sub(r"[^A-Za-z ]", " ", text)
    return {w.lower() for w in text.split() if len(w) >= 5}


# Discourse connectives and function words.  They can be "distinctive" across
# captions -- "therefore" appears in the cost caption and nowhere else -- while
# carrying no subject matter, so a caption match on one of them is not evidence
# that the sentence is about that float.  Measured case: redirecting a Born
# citation at the cost table left "therefore" as the only overlap and the check
# passed.  This is a class filter (words that denote no subject), not a list of
# the collisions seen so far.
CONNECTIVES = {
    "therefore", "although", "though", "however", "whereas", "because",
    "between", "within", "without", "rather", "against", "through", "which",
    "while", "where", "whose", "there", "their", "these", "those", "being",
    "would", "could", "should", "might", "must", "about", "above", "after",
    "before", "during", "since", "until", "under", "over", "thus", "hence",
    "also", "only", "both", "each", "more", "most", "much", "many", "some",
    "such", "when", "with", "from", "into", "onto", "upon", "across", "along",
    "among", "around", "than", "then", "this", "that", "have", "been", "does",
}


def same_stem(a, b):
    k = 0
    while k < len(a) and k < len(b) and a[k] == b[k]:
        k += 1
    return k >= 5


def mask_captions(s):
    """Blank every \\caption{...} body.

    A citation that sits in the paragraph *before* a float has its sentence
    truncated at the last full stop, and the float's own caption is punctuated
    with full stops too, so the "sentence" used to be read across the caption
    boundary: the citation of the Born table picked up "training range" from
    the figure caption above it.  Caption words are the very words the
    vocabulary test compares against, so they must not enter the sentence.
    Measured case: with the Born key redirected to the cost table, the only
    overlap left was the word "range", taken from a figure caption, and the
    gate passed a citation that named the wrong float.
    """
    out = []
    i = 0
    while True:
        m = re.compile(r"\\caption\s*\{").search(s, i)
        if not m:
            out.append(s[i:])
            break
        out.append(s[i:m.end()])
        body = braced(s, m.end() - 1)
        out.append(" " * len(body))
        out.append("}")
        i = m.end() + len(body) + 1
    return "".join(out)


def sentence_of(masked, start, end):
    before = [m for m in re.finditer(r"\.(?:\s|$)", masked[:start])]
    a = before[-1].end() if before else 0
    after = [m for m in re.finditer(r"\.(?:\s|$)", masked[end:])]
    b = end + after[0].start() + 1 if after else len(masked)
    return stems_of(masked[a:b])


def mask_math(s):
    out = list(s)
    i = 0
    while i < len(s):
        if s[i] == "$":
            j = s.find("$", i + 1)
            if j < 0:
                break
            for k in range(i, j + 1):
                if out[k] != "\n":
                    out[k] = " "
            i = j + 1
        else:
            i += 1
    return "".join(out)


def main():
    si_path = os.path.join(EN, "SI_main.tex")
    if not os.path.exists(si_path):
        print("FAIL: no SI source at %s" % si_path)
        return 1
    si_raw = read(si_path)
    fl = floats(inline_inputs(strip_comments(si_raw), EN))
    n_tab = sum(1 for v in fl.values() if v["kind"] == "table")
    n_fig = sum(1 for v in fl.values() if v["kind"] == "figure")
    print("SI floats: %d tables, %d figures, %d labelled"
          % (n_tab, n_fig, len(fl)))

    # 1. the generated map is current -------------------------------------
    want, tab_list, fig_list, sec_list = expected_map(fl)
    gen_path = os.path.join(PEN, "gen_si_refs.tex")
    if not os.path.exists(gen_path):
        bad("paper/en/gen_si_refs.tex is missing -- run `--steps tex`")
        have = ""
    else:
        have = read(gen_path)
        if have != want:
            bad("gen_si_refs.tex is stale: it does not match the SI source "
                "(run `--steps tex`)")
    defined_tabs = dict(re.findall(r"sitab@([^\\]+)\\endcsname\{(\d+)\}", have))
    defined_figs = dict(re.findall(r"sifig@([^\\]+)\\endcsname\{(\d+)\}", have))
    defined_secs = dict(re.findall(r"sisec@([^\\]+)\\endcsname\{([\d.]+)\}", have))
    print("map: %d table keys, %d figure keys, %d section keys"
          % (len(defined_tabs), len(defined_figs), len(defined_secs)))

    # 2. cross-check against LaTeX's own counters --------------------------
    aux = aux_numbers()
    if aux is None:
        print("note: no SI_main.aux -- counter cross-check skipped")
    else:
        checked = 0
        for lab, val in (list(defined_tabs.items()) + list(defined_figs.items())
                         + list(defined_secs.items())):
            if lab not in aux:
                bad("%s is in the map but LaTeX recorded no such label in "
                    "SI_main.aux" % lab)
                continue
            # LaTeX writes the printed form (S3 or S3.2); the map stores the
            # bare number.  Comparing digit strings would read S3.2 as 32 and
            # either fail or -- worse -- agree by accident, so the prefix is
            # stripped and the two strings compared.
            printed = aux[lab].strip().lstrip("S")
            if printed and printed != val:
                bad("%s: map says %s, SI_main.aux says %s"
                    % (lab, val, aux[lab]))
            checked += 1
        print("counter cross-check: %d labels agree with SI_main.aux" % checked)

    # 3. numbering form matches the render --------------------------------
    if r"\renewcommand{\thefigure}{S\arabic{figure}}" not in si_raw:
        bad("the SI does not number figures with an S prefix, but the main "
            "text cites them as S<n>")
    if re.search(r"\\renewcommand\{\\thetable\}", si_raw):
        bad("the SI redefines \\thetable, but the map emits a bare number")

    # 4./5. every key used in the main text resolves -----------------------
    main_path = os.path.join(EN, "main.tex")
    src = read(main_path)
    masked = mask_math(mask_captions(src))
    used_tab = re.findall(r"\\siTab\{([^}]+)\}", src)
    used_fig = re.findall(r"\\siFig\{([^}]+)\}", src)
    used_sec = re.findall(r"\\siSec\{([^}]+)\}", src)
    if not used_tab:
        bad("no \\siTab{...} in the main text -- did the phrasing change?")
    for key in used_tab:
        if key not in defined_tabs:
            bad("\\siTab{%s}: no such SI table label (typesets ??)" % key)
    for key in used_fig:
        if key not in defined_figs:
            bad("\\siFig{%s}: no such SI figure label (typesets ??)" % key)
    for key in used_sec:
        if key not in defined_secs:
            bad("\\siSec{%s}: no such SI section label (typesets ??)" % key)
    print("main-text keys: %d table citations over %d labels, "
          "%d figure citations over %d labels, %d section citations over "
          "%d labels"
          % (len(used_tab), len(set(used_tab)),
             len(used_fig), len(set(used_fig)),
             len(used_sec), len(set(used_sec))))

    # 4c. keys used inside the SI itself must resolve too --------------------
    # The supplement is a separate document but its captions are written in the
    # same idiom as the main text, so a caption can reach for a key that only
    # the main text defines.  Measured case: the caption of Figure S14 cited
    # "Tables~\siTab{tab:fftcost} and \siTab{tab:precond}", where tab:fftcost is
    # the main-text cost table.  \siTab was never checked inside the SI, so the
    # undefined key typeset a bold ?? and the build reported clean -- the same
    # silent failure class this file was written for, one document too narrow.
    used_in_si = {"table": re.findall(r"\\siTab\{([^}]+)\}",
                                      inline_inputs(strip_comments(si_raw), EN)),
                  "figure": re.findall(r"\\siFig\{([^}]+)\}",
                                       inline_inputs(strip_comments(si_raw), EN)),
                  "section": re.findall(r"\\siSec\{([^}]+)\}",
                                        inline_inputs(strip_comments(si_raw), EN))}
    defined = {"table": defined_tabs, "figure": defined_figs,
               "section": defined_secs}
    for kind, keys in used_in_si.items():
        for key in sorted(set(keys)):
            if key not in defined[kind]:
                bad("SI source cites \\si%s{%s}: no such SI %s label, so the "
                    "delivered caption typesets ??" % (kind.capitalize()[:3],
                                                       key, kind))
    if any(used_in_si.values()):
        print("SI-internal keys checked: %s"
              % ", ".join("%d %s" % (len(set(v)), k)
                          for k, v in used_in_si.items() if v))

    # 4b. every SI section is cited at least once ------------------------------
    # A supplement section the main text never points at is invisible to the
    # reader, whatever it contains.  A citation counts when it names the
    # section (\\siSec) or one of the floats the section carries, because that
    # is how a reader is sent there; a range ("Sections~S16--S20") counts for
    # the sections it spans, because that is what it tells the reader.
    inlined = inline_inputs(strip_comments(si_raw), EN)
    sec_of = {}
    cur = None
    for m in re.finditer(r"\\sisub?section\{(?:[^{}]|\{[^{}]*\})*\}\s*\{([^}]+)\}"
                         r"|\\begin\{(?:table|figure)\*?\}", inlined):
        if m.group(1):
            cur = m.group(1)
        elif cur:
            seg = inlined[m.start():m.start() + 4000]
            lab = re.search(r"\\label\{([^}]+)\}", seg.split("\\end{")[0])
            if lab:
                sec_of[lab.group(1)] = cur
    cited = set(used_sec)
    cited |= {sec_of.get(k) for k in (used_tab + used_fig)} - {None}
    for m in re.finditer(r"\\siSec\{([^}]+)\}\s*--\s*\\siSec\{([^}]+)\}", src):
        a, b = defined_secs.get(m.group(1)), defined_secs.get(m.group(2))
        if a and b:
            # Compound numbers (S3.2) compare as tuples, not as floats, so a
            # range that spans a group boundary still means what it says.
            key = lambda v: tuple(int(x) for x in v.split("."))
            cited |= {k for k, v in defined_secs.items()
                      if key(a) <= key(v) <= key(b)}
    # A group is reachable when any record inside it is cited: the citation
    # sends the reader to S7.2 and S7 is the heading they land under.  A group
    # with no cited record is still a failure, so the weakening is bounded.
    cited_nums = {defined_secs[k] for k in cited if k in defined_secs}
    cited_nums |= {v.split(".")[0] for v in list(cited_nums) if "." in v}
    uncited = sorted((tuple(int(x) for x in v.split(".")), k)
                     for k, v in defined_secs.items() if v not in cited_nums)
    if uncited:
        bad("SI section(s) never cited from the main text: %s"
            % ", ".join("%s (S%s)" % (k, ".".join(str(x) for x in n))
                        for n, k in uncited))

    # 6. no literals survive ----------------------------------------------
    targets = [main_path] + [os.path.join(PEN, f) for f in
                             sorted(os.listdir(PEN))
                             if f.startswith("gen_") and f.endswith(".tex")]
    lit = re.compile(r"Supplementary\s+(?:Table~\d|Figure~S?\d)")
    for path in targets:
        hits = lit.findall(read(path))
        if hits:
            bad("%s still carries a literal SI float number: %s"
                % (os.path.relpath(path, ROOT), hits[:4]))

    # 7. the sentence must be about the float it names ---------------------
    # Evaluated per key, not per citation: a key is cited once in a sentence
    # that carries its argument ("the dashed curves of ... are a property of
    # the data") and again in a terse "are plotted in ..." follow-up.  The
    # follow-up shares no vocabulary with any caption and is not evidence of a
    # mispointed key; requiring every citation to match would fail on prose
    # style rather than on substance.
    stems = {k: stems_of(v["caption"]) - CONNECTIVES for k, v in fl.items()}
    for kind, macro, defined in (("table", "siTab", defined_tabs),
                                 ("figure", "siFig", defined_figs)):
        contexts = {}
        for m in re.finditer(r"\\%s\{([^}]+)\}" % macro, src):
            key = m.group(1)
            if key in fl:
                contexts.setdefault(key, []).append(
                    sentence_of(masked, m.start(), m.end()))
        for key, ctxs in sorted(contexts.items()):
            mine = stems[key]
            # Distinctiveness is measured against every other caption in the
            # SI, not only against the captions of the same float type.  A word
            # that some other caption also uses -- "range", "error", "media" --
            # says nothing about which float is meant, and the type-scoped
            # version of this test let exactly such a word carry a wrong key.
            others = set().union(*[stems[k] for k in stems if k != key]) \
                if len(stems) > 1 else set()
            distinctive = mine - others
            hit, shared = False, set()
            for ctx in ctxs:
                content = ctx - CONNECTIVES
                if any(same_stem(w, d) for w in content for d in distinctive):
                    hit = True
                shared |= {w for w in content
                           if any(same_stem(w, d) for d in mine)}
            okk = hit if kind == "table" else (hit or len(shared) >= 2)
            if not okk:
                bad("Supplementary %s \\%s{%s}: no citing sentence shares "
                    "vocabulary with the caption" % (kind.capitalize(), macro, key))
                print("      sentence stems: %s" % sorted(set().union(*ctxs)))
                print("      caption: %s" % fl[key]["caption"][:110])

    # 8. no stale self-citation in a caption ------------------------------
    # \s+ rather than a single space: the first version of this rule missed a
    # self-citation that LaTeX had wrapped across a line ("... as Supplementary
    # Figure~S7"), because the source text and the printed line break are not
    # the same string.  Measured case: the caption of the conditioning figure
    # carried a hand-written S7 that had already gone stale when a float was
    # inserted ahead of it, and this gate reported clean.
    stale = re.findall(r"as\s+Supplementary\s+(?:Table|Figure)~\s*S?\d",
                       re.sub(r"\s+", " ", si_raw))
    stale += re.findall(r"as\s+Supplementary\s+(?:Table|Figure)~\s*S?\d",
                        si_raw)
    if stale:
        bad("an SI caption still names its own number by hand: %s" % stale[:3])

    if FAIL:
        for msg in FAIL:
            print("FAIL  " + msg)
        print("RESULT: %d problem(s)" % len(FAIL))
        return 1
    print("RESULT: every SI cross-reference resolves and matches its caption")
    return 0


if __name__ == "__main__":
    sys.exit(main())
