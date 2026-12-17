# -*- coding: utf-8 -*-
"""Gate: no previously-corrected wrong number may reappear in the deliverables.

Every item below was a real defect that survived into a finished draft at
least once.  Each carries the reason it was wrong, because a bare list of
strings decays into superstition; the comment is what lets the next person
decide whether a new occurrence is the same defect or a different one.

The check reads the response letter (docx) and the bilingual reply sheet, the
two places where a stale number is most likely to survive, because they are
hand-edited text rather than generated output.

    python code/check_stale_strings.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESUB = os.path.join(ROOT, "resubmit-workbuddy")

# (needle, why it must not appear)
BANNED = [
    # data ladder: the ladder is 1536 -> 12288, i.e. eightfold over three
    # doublings; "4x" contradicted the three per-doubling factors beside it.
    ("4x larger training set", "data ladder is eightfold, not 4x"),
    ("数据增至 4 倍", "data ladder is eightfold, not 4x"),
    # per-doubling factors must come from the unrounded seed means.
    ("1.41, 1.48 and 1.43", "rounded-from-display factors; use 1.42, 1.48, 1.44"),
    ("1.41、1.48、1.43", "rounded-from-display factors; use 1.42、1.48、1.44"),
    ("factor per doubling is 1.41", "rounded-from-display factors"),
    ("每翻倍因子为 1.41", "rounded-from-display factors"),
    # sign-flip floor: 2/8 = 0.25 is the TWO-SIDED minimum; one-sided is 0.125.
    ("one-sided minimum p", "n=3 floor 0.25 is two-sided"),
    ("单侧最小 p 为 0.25", "n=3 floor 0.25 is two-sided"),
    # BH-FDR: three raw-significant Marmousi comparisons, zero survive.
    ("3 of 8 comparisons lose significance", "reads as five still significant"),
    ("3/8 失去显著", "reads as five still significant"),
    # 300-epoch arm was extended to three seeds; the one-seed figures are stale.
    ("0.088", "300-epoch in-band floor is 0.091 (three seeds)"),
    ("3.6% lower", "300-epoch gain is 0.9% (three seeds)"),
    ("one 300-epoch run (one seed)", "300-epoch arm has three seeds"),
    ("单次 300 epoch 训练（1 种子）", "300-epoch arm has three seeds"),
    # once the gradient statistics were reported, two of the three named
    # tests were done, not one.
    ("one of the three tests you name is now reported and two are not",
     "two of the three named tests are now reported"),
    ("您所列三项检验中，一项已报告，两项未做", "two of the three named tests are now reported"),
    # the gradient statistics were reported alongside the mode-resolved error
    # table; the reply used to say only two of the three named tests were
    # reported while the crossed test below already reported the third.
    ("Two of the three are reported", "all three named tests are reported"),
    ("三项中已完成两项", "all three named tests are reported"),
    # the 300-epoch gain is a same-seed paired difference of -0.0001, not a
    # percentage; the percentage phrasing was withdrawn in round 11.
    ("0.9% lower", "same-seed paired difference is -0.0001 [-0.0010, 0.0008]"),
    ("低 0.9%", "same-seed paired difference is -0.0001 [-0.0010, 0.0008]"),
    # TOST and the gradient statistics are both reported now.
    ("We did not run TOST", "TOST was run on the no-effect arm"),
    ("未执行 TOST", "TOST was run on the no-effect arm"),
    ("per-mode gradient statistics remain unrun", "gradient statistics are reported"),
    ("逐模态梯度统计仍未做", "gradient statistics are reported"),
]

# (needle, what must be present instead)
REQUIRED = [
    ("eightfold larger", "data ladder wording"),
    ("1.42, 1.48 and 1.44", "unrounded per-doubling factors"),
    ("0.091", "300-epoch three-seed floor"),
    ("The first two return negative", "correct count of the reported named tests"),
    ("per-mode gradient statistics are reported", "gradient statistics reported"),
    ("0.0909", "300-epoch same-seed floor"),
    ("-0.0001", "same-seed 300- against 55-epoch difference"),
]


def collect():
    chunks = []
    docx = os.path.join(RESUB, "Response-to-Reviewers.docx")
    try:
        from docx import Document
        d = Document(docx)
        chunks.append("\n".join(p.text for p in d.paragraphs))
    except Exception as exc:                       # pragma: no cover
        print("WARN: cannot read %s (%s)" % (docx, exc))
    md = os.path.join(RESUB, "02-审稿意见与回复-中英对照.md")
    if os.path.exists(md):
        chunks.append(open(md, encoding="utf-8").read())
    return "\n".join(chunks)


def main():
    text = collect()
    if not text.strip():
        print("FAIL: no deliverable text collected")
        return 1
    bad = 0
    for needle, why in BANNED:
        n = text.count(needle)
        if n:
            bad += 1
            print("FAIL: %r appears %d time(s) -- %s" % (needle, n, why))
    missing = 0
    for needle, why in REQUIRED:
        if text.count(needle) == 0:
            missing += 1
            print("FAIL: required %r absent -- %s" % (needle, why))
    print("checked %d banned and %d required strings over %d characters"
          % (len(BANNED), len(REQUIRED), len(text)))
    if bad or missing:
        print("RESULT: %d banned, %d required-missing" % (bad, missing))
        return 1
    print("RESULT: no stale number reappeared")
    return 0


if __name__ == "__main__":
    sys.exit(main())
