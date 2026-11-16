# -*- coding: utf-8 -*-
"""Rewrite the conclusion: three paragraphs, macro-driven, scoped."""
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "submission", "paper_en", "main.tex")
with io.open(P, encoding="utf-8") as fh:
    src = fh.read()

i = src.find("\\section{Conclusion}\n\\label{sec:concl}\n")
j = src.find("\\bibliographystyle{IEEEtran}", i)
if i < 0 or j < 0:
    sys.exit("[FAIL] conclusion block not found")

NEW = r"""\section{Conclusion}
\label{sec:concl}
On a paired periodic Lippmann--Schwinger benchmark we study the cross-frequency
generalisation of a Fourier neural operator trained on $f\in[1,4]$ and evaluated
to $f=12$ on a fixed $64^{2}$ grid. Across the five tested contrast levels the
error grows gradually inside the training band and degrades sharply immediately
beyond its upper edge: the band-edge ratio
$r_{1}=\varepsilon(5)/\varepsilon(4)$ runs from \CliffLo{} to \CliffHi. At higher
frequencies the error approaches a plateau close to that of the trivial
incident-field predictor, at \TrivRatioLo--\TrivRatioHi$\times$ it rather than at
a fraction of it. Within the tested configurations, training-band width is the one
intervention that consistently shifted the boundary: \CapFactor-fold more
parameters, a training set \NDataSizeFactor-fold larger and a larger retained-mode
budget each moved the in-band floor without moving it, and an architecture change
moved the plateau without moving it. With all three meshes present in training,
the transition stays at a similar frequency on $64^{2}$, $96^{2}$ and $128^{2}$,
and cells matched in points per wavelength but differing in frequency straddle it
by up to \CrossPairRatioMax$\times$. The benchmark fixes the medium, the incidence
direction and the discretisation and moves only $f$: that is a paired frequency
comparison, not a separation of frequency from sampling density, since on a fixed
grid the two co-vary and no result here is read as decoupling them.

The paper contributes that benchmark and a depth-selected finite Born-basis
correction, in three steps that are not interchangeable. A two-term anchor
$aB_1+bB_2$ fitted on \AnchNFit\ in-band reference pairs, with no gradient training
and no target-frequency label, keeps $r_{1}$ at \AnchRatioLo--\AnchRatioHi\ and
ends \AnchWinOut$\times$ below the trained operator's plateau at
$v_{\max}=0.25$; it establishes that a low-order, explicitly frequency-dependent
representation suppresses the step. Selecting the expansion depth on a disjoint
in-band prefix carries the result: the depth-selected head lowers the out-of-band
plateau below the trained operator's at all five contrast levels, by
\DAWinOut$\times$ at $v_{\max}=0.25$ and by at least a factor of two at
$v_{\max}=1.00$, with its in-band advantage confined to $v_{\max}\le0.50$. A
learned residual on top improves the composite's in-band error by
\BATwoWinIn$\times$ against the trained operator (\DAGainHeadIn$\times$ against the
head itself) while the composite stays \BATwoWinOut$\times$ below the trained
operator out of band; its plateau stands at \BATwoVsHeadPctMid\% of the head's, so
the out-of-band gain is the head's and the residual refines the in-band fit. The
additional out-of-band benefit of the residual over the head is not established at
$v_{\max}=1.00$. The calibration costs \AnchNFit\ in-band reference pairs per arm.

The results suggest that improving frequency extrapolation needs more than
capacity or training-set size inside a fixed band, and that explicit
frequency-dependent representations of the kind examined here are a complementary
route when in-band reference solutions are available for calibration. The
conclusions are limited to the periodic two-dimensional scalar formulation, the
tested contrast range, three medium correlation lengths and two loss tangents, and
the primary sweep couples physical frequency with points per wavelength through
its fixed grid. The correction is calibrated separately for each contrast, and its
transfer to unseen contrasts is not established. Other spatial scales, other loss
settings, three-dimensional or vector-valued wave problems and field measurements
remain open.

"""

src = src[:i] + NEW + src[j:]
with io.open(P, "w", encoding="utf-8") as fh:
    fh.write(src)
print("[ok] conclusion rewritten")
