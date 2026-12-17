import re

p = "submission/paper_en/main.tex"
s = open(p, encoding="utf-8").read()
a = s.replace("then saturates near\nthe trivial incident-field baseline.",
              "then saturates near the trivial baseline.")
a = a.replace("and its value is a prediction at a frequency where no\n"
              "reference solve exists. The study is two-dimensional, on one grid, for the\n"
              "periodic discrete operator; no open-domain test is reported.",
              "and its value is predicting a frequency with no reference solve. The study is\n"
              "two-dimensional, single-grid and periodic-discrete; no open-domain test is\n"
              "reported.")
open(p, "w", encoding="utf-8").write(a)
ab = a.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
ab = re.sub(r"\\[A-Za-z]+\{[^}]*\}", "X", ab)
ab = re.sub(r"\\[A-Za-z]+", " X ", ab)
ab = re.sub(r"[${}\\]", " ", ab)
print("words", len(ab.split()))
