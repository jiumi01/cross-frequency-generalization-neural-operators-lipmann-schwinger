import re

p = "submission/paper_en/main.tex"
s = open(p, encoding="utf-8").read()

old = r"""The increment is bounded in the mean, but not sample by sample, by the
quadrature sum $\sqrt{\varepsilon^2+\delta_{64\to256}^2}$, an RMS relation
violated on \GridBoundViolPctFfour\% of the test media at $f=4$, where the two
error vectors are as often anti-aligned as aligned, at a mean cosine of
\GridBoundCosFfour. The violation fraction is reported as a coincidence
statistic rather than as a defect: \GridBoundViolPctFfour\% is what
uncorrelated errors give, so at the resolution this test can see the reference
discretisation and the model error are independent, and the two add in
quadrature on average over media."""

new = r"""The reference increment and the model error combine, on average, as a
quadrature sum: $\sqrt{\varepsilon^2+\delta_{64\to256}^2}$ reproduces the
measured error to within \GridBoundSlackPct\% at $f=4$ and
\GridBoundSlackPctFive\% at $f=5$, so the discretisation adds nothing measurable
to an error eight times its size. The relation is an RMS identity rather than a
bound with slack: pointwise it fails on \GridBoundViolPctFfour\% of the media at
$f=4$, at a worst ratio of \GridBoundRatioMaxFfour, and the two error vectors
are uncorrelated, at a mean cosine of \GridBoundCosFfour{} and negative on
\GridBoundCosNegPctFfour\% of the media. \GridBoundViolPctFfour\% is what
uncorrelated errors give, which is why the mean closes: the cross term vanishes
on average instead of the inequality holding sample by sample."""

assert old in s, "paragraph not found"
s = s.replace(old, new)
open(p, "w", encoding="utf-8").write(s)
print("patched")
