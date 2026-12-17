"""Byte and content digests for the six delivered files.

Why two digests: the .docx files are re-saved by python-docx, and the zip
container stamps each entry with the save time, so the byte digest changes on
every rebuild even when not one character moves.  Reporting only the byte
digest therefore records "the file I happened to hold", not the text the
reviewer will read.  The content digest is taken over the paragraph text of
word/document.xml with tags stripped, entities decoded and runs of spaces
collapsed, so it is stable across re-saves and still moves if any sentence,
number or item count changes.

PDFs are byte-stable (they are written once), so for them the byte digest is
the meaningful one; the content digest is still printed as a cross-check.
"""
import hashlib
import os
import re
import shutil
import subprocess
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "resubmit-workbuddy")

FILES = [
    "Revised-Manuscript.pdf",
    "Highlighted-Manuscript.pdf",
    "Supplementary.pdf",
    "Response-to-Reviewers.docx",
    "Resubmission-Checklist.docx",
    "Revised-Manuscript.tex",
]


def docx_text(path):
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    paras = re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)
    txt = "\n".join(re.sub(r"<[^>]+>", "", p) for p in paras)
    for a, b in (("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'),
                 ("&apos;", "'")):
        txt = txt.replace(a, b)
    return re.sub(r"[ \t]+", " ", txt)


def pdf_text(path):
    if not shutil.which("pdftotext"):
        return None
    raw = subprocess.run(["pdftotext", "-q", path, "-"], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, check=False).stdout
    return re.sub(r"[ \t]+", " ", raw.decode("utf-8", "replace"))


def h(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def main():
    print("%-30s %10s  %-16s %-16s %s" % ("file", "bytes", "byte-sha256",
                                          "text-sha256", "text chars"))
    for name in FILES:
        path = os.path.join(OUT, name)
        blob = open(path, "rb").read()
        if name.endswith(".docx"):
            txt = docx_text(path)
        elif name.endswith(".pdf"):
            txt = pdf_text(path)
        else:
            txt = open(path, encoding="utf-8").read()
        assert txt, name
        print("%-30s %10d  %-16s %-16s %d" % (
            name, len(blob), hashlib.sha256(blob).hexdigest()[:16], h(txt), len(txt)))

    # the two facts a reader checks first; both must be zero
    doc = docx_text(os.path.join(OUT, "Response-to-Reviewers.docx"))
    print("\nletter placeholders: %d" % len(re.findall(r"\{(?:M|SI)[^}]*\}", doc)))
    print("letter TeX ties:     %d" % doc.count("~"))
    print("letter items:        %d" % len(re.findall(r"Adoption status", doc)))


if __name__ == "__main__":
    main()
