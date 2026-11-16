# -*- coding: utf-8 -*-
"""One-off surgery: tighten Section VI (discussion) and Section VII (conclusion)."""
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "submission", "paper_en", "main.tex")
with io.open(P, encoding="utf-8") as fh:
    src = fh.read()
LOG = []


def rep(old, new, name):
    global src
    n = src.count(old)
    if n != 1:
        sys.exit("[FAIL] %s: anchor occurs %d times" % (name, n))
    src = src.replace(old, new, 1)
    LOG.append(name)


# ------------------------------------------------------- VI-A: plateau level --
rep(
    "The plateau is therefore a level the operator reaches while still\n"
    "emitting a correction that is, on average, opposed to the field it should cancel.",
    "These measurements indicate that the out-of-band plateau is associated with both\n"
    "a reduction in the predicted scattered-field energy and a loss of alignment with\n"
    "the reference field. The negative signed alignment further suggests that what the\n"
    "model does emit is, on average, oppositely oriented to the field it should add.\n"
    "That is a statement about the statistics of the output, not about the internal\n"
    "mechanism that produces them.",
    "VI-A plateau sentence",
)

# ------------------------------------------------ VI-A: Neumann paragraph -----
rep(
    "The Neumann series offers an account of why the boundary sits where it does. It\n"
    "carries the propagator's dependence on $f$ analytically in its first term\n"
    "$B_1=\\kappa^{2}G\\,(v\\,\\psi_{\\mathrm{inc}})$, which an FFT produces at any\n"
    "frequency without a solve and without a label. Every higher term applies the same\n"
    "operator to the one before it, so what the series adds is governed by\n"
    "$\\|\\kappa^{2}\\widehat{G}_{\\kappa}v\\|$, whose frequency dependence the loss tangent\n"
    "holds within \\PropSpread$\\times$ on each fixed arm (Supplementary\n"
    "Table~\\siTab{tab:propnorm}) while the error itself moves by\n"
    "\\CliffLo--\\CliffHi$\\times$ across the boundary. Supplying that analytic part moves\n"
    "the boundary, and the eight mechanism exclusions leave it in\n"
    "place; the bound of Section~\\ref{sec:bound} supplies a data-side scale only, since the\n"
    "architectures instantiated here do not satisfy its premise.",
    "The frequency dependence of the Lippmann--Schwinger operator motivates an explicit\n"
    "scattering basis; it does not explain where the boundary sits. In the Born\n"
    "expansion the first correction $B_1=\\kappa^{2}G\\,(v\\,\\psi_{\\mathrm{inc}})$ already\n"
    "carries the frequency dependence of the propagator, and an FFT produces it at any\n"
    "frequency without a solve and without a label. Every higher term applies the same\n"
    "operator to the one before it, so what the series adds is governed by the size of\n"
    "$\\kappa^{2}\\widehat{G}_{\\kappa}v$, whose frequency dependence the loss tangent holds\n"
    "within \\PropSpread$\\times$ on each fixed arm (Supplementary\n"
    "Table~\\siTab{tab:propnorm}) while the error itself moves by\n"
    "\\CliffLo--\\CliffHi$\\times$ across the boundary. That contrast is what makes the\n"
    "analytic part worth supplying, and Section~\\ref{sec:borncorr} shows that supplying\n"
    "it works. It does not follow that the convergence of the Born series sets the\n"
    "location of the transition: convergence is a property of the spectrum of the full\n"
    "scattering operator, and the norm and depth diagnostics used here are not a\n"
    "spectral analysis of it. The expansion is therefore read as a useful\n"
    "frequency-dependent representation, not as a demonstrated explanation of the\n"
    "boundary.",
    "VI-A Neumann paragraph",
)

# ------------------------------------------------ VI-A: residual paragraph ----
rep(
    "The learned residual then carries the multiple scattering a finite expansion\n"
    "leaves out, which is why the depth scan lowers the plateau before the residual is\n"
    "added and why the residual restores the in-band level. An analytic\n"
    "frequency-dependent term therefore moves the boundary; the mechanism behind the\n"
    "transition itself remains open.\n\n"
    "Two design consequences follow. The Born prior has to be calibrated inside the\n"
    "band, because beyond $v_{\\max}\\ge0.25$ the uncalibrated series diverges.\n"
    "Agreement across ensemble members is no substitute for an out-of-band measurement,\n"
    "because the members err together.",
    "The residual network is introduced to approximate what the finite expansion leaves\n"
    "out, and what the experiments support is narrower than that description. The\n"
    "residual improves the in-band fit; its effect on the plateau depends on contrast;\n"
    "and at $v_{\\max}=1.00$ its additional out-of-band benefit over the head is not\n"
    "statistically established (Section~\\ref{sec:resid}). The evidence therefore\n"
    "supports the depth-selected head as the principal source of the out-of-band\n"
    "improvement, with residual learning acting mainly as in-band refinement. An\n"
    "analytic frequency-dependent term moves the boundary; which mechanism sets the\n"
    "transition itself remains open, and none of the measurements here identifies it.\n\n"
    "Two design consequences follow. The Born prior has to be calibrated inside the\n"
    "band, because from $v_{\\max}\\ge0.25$ the uncalibrated series diverges. Agreement\n"
    "across ensemble members is no substitute for an out-of-band measurement, because\n"
    "the members err together.\n\n"
    "The projection bound of Section~\\ref{sec:bound} plays a diagnostic role and no\n"
    "more. It is a representation-level reference for predictors whose output is\n"
    "strictly confined to a Fourier subspace, and the outputs here are not, because the\n"
    "pointwise nonlinearities regenerate out-of-band content. It therefore answers one\n"
    "question --- whether the energy a prescribed mode budget omits is large enough to\n"
    "account for the measured error --- and at the deployed budget the answer is that it\n"
    "is not (Section~\\ref{sec:spectrum}). It does not establish the cause of the\n"
    "plateau.",
    "VI-A residual and bound",
)

# ----------------------------------------------------------- VI-B rewrite -----
iB = src.find("\\subsection{Scope and limitations}\n\\label{sec:confounds}\n")
iC = src.find("\\subsection{Practical implications}\n")
iC_end = src.find(
    "\n% ===========================================================================\n"
    "\\section{Conclusion}",
    iC,
)
if iB < 0 or iC < 0 or iC < iB or iC_end < 0:
    sys.exit("[FAIL] VI-B or VI-C block not found")

NEW_B = r"""\subsection{Scope and limitations}
\label{sec:confounds}
The findings should be read within the numerical setting that produced them. A
control in which $v_{\max}$ is spread uniformly over $[0.05,1.00]$ during training,
so that the model is never told which contrast it faces, retains the step: its
band-edge ratio at $v_{\max}=0.25$ is $\MixedRatio\pm\MixedRatioSD$ across seeds,
and its out-of-band error lies in \MixedPlateauLo--\MixedPlateauHi\ across the five
evaluation contrasts (Supplementary Table~\siTab{tab:si_mixed}). The transition is
therefore not an artefact of having been trained at a single contrast, although
this control does not show that contrast has no effect on its magnitude.

First, the main sweep runs on a fixed $64^{2}$ grid, so points per wavelength fall
from $16$ at $f=4$ to $5.3$ at $f=12$. The multi-resolution experiments show that
the transition location is stable across the tested $64^{2}$, $96^{2}$ and
$128^{2}$ meshes. This reduces the likelihood that the transition is set by the
spatial resolution alone over the tested range, but it does not fully decouple
physical frequency from sampling density, and an interaction between them outside
$64^{2}$--$128^{2}$ is not excluded.

Second, all experiments use a fixed loss tangent, $\gamma=0.05$ in the main sweep
and $\gamma=0.10$ in the replication. The choice controls the growth of the
continuum propagator norm, but absolute error levels and the attained discrete
operator norm remain $\gamma$-specific, so the quantitative results are reported
under that setting. The correction itself replicates at $\gamma=0.10$: the anchor
holds $r_{1}$ at \GamAnchorR\ and the in-band-selected head sits \GamHeadPlat\ on
the plateau against \GamTrainPlat\ for the trained operator, a \GamGain$\times$
reduction (Supplementary Section~\siSec{secS:losstan}).

Third, the main sweep uses one correlation length. Two further families, at $0.06$
and $0.24$, reproduce the cliff--plateau shape, with band-edge ratios $r_{1}$ of
\ClSixRone\ and \ClTwoFourRone\ against \ClMainRone\ for the main family and
plateau-to-baseline ratios of \ClSixRatio\ and \ClTwoFourRatio\ (Supplementary
Section~\siSec{secS:cl}); media with substantially different correlation scales or
non-Gaussian structure are not covered.

Fourth, the formulation is two-dimensional and scalar. Extension to
three-dimensional problems, vector electromagnetic fields or other wave systems is
unverified.

Fifth, each arm is trained with \NumSeeds{} to \NumSeedsMax{} seeds. The principal
comparisons are paired on media and tested at seed level, so the seed count is the
binding constraint on every arm-level interval, and a comparison that does not
resolve is reported as unresolved rather than as equality. Some claims are narrower
than the benchmark: the band-width statement is verified on the FNO and the base
U-Net and not on the DeepONet, the architecture comparison covers two contrasts and
does not separate the mechanism behind the plateau, and the data-quantity ladder is
nested at the reference budget and one contrast.

Finally, no field data enter this paper. The test of Section~\ref{sec:ladder}
extracts windows from an interpreted velocity model, converts them into contrast
fields and solves them in the same periodic formulation; it is a structural
generalisation test on a numerical model, not a validation against measured seismic
or field-acquisition data. Extending the benchmark to field observations would
require a compatible propagation model, an independently estimated contrast
distribution, and repeated measurements of the same structure at several
frequencies. These limitations define the scope of the conclusions above.
\label{sec:measured}

"""

# ----------------------------------------------------------- VI-C rewrite -----
NEW_C = r"""\subsection{Practical implications}
Four considerations follow for designing neural operators for frequency-domain
scattering problems, each stated within the configuration that produced it.

First, the retained Fourier-mode budget should be considered together with the
target frequency and the spatial discretisation, not on its own. For the
discretisation and FNO configuration examined here the budget on the order of
$f_{\mathrm{target}}$ is a usable starting point, but it is read off one
discretisation, one architecture and one frequency range; it is an empirical
sizing heuristic and not a scaling law, and it should be re-checked when the grid,
the operator or the range changes.

Second, when prediction is required beyond the training range, extending the
training-frequency coverage should be considered before enlarging the training set
inside an unchanged band. In this benchmark the error has passed $85\%$ of its
plateau within \PlateauAt\,$f_{\mathrm{train}}$ of the edge, whereas a
\NDataSizeFactor-fold larger training set moves the plateau by
\NDataPlatSpread\%; frequency coverage and sample quantity address different parts
of the problem.

Third, capacity should not be assumed to compensate for insufficient frequency
coverage. Within the tested configurations a \CapFactor-fold increase in parameter
count mainly moves the in-band error, and the observed transition stays where it
was.

Fourth, where a suitable Born representation is available and in-band reference
solutions can be obtained, a finite Born-basis head calibrated on those pairs
supplies an explicit frequency-dependent component. Its performance depends on the
contrast range, on the calibration data and on the selected expansion depth: the
results here support contrast-specific calibration under the tested settings, not
direct transfer to arbitrary unseen contrasts. The per-sample cost against the
unpreconditioned Krylov reference is measured in Supplementary
Section~\siSec{secS:cost}, so any speed-up quoted against a preconditioned solver
is an upper bound.

"""

src = src[:iB] + NEW_B + NEW_C + src[iC_end:]
LOG.append("VI-B / VI-C rewritten")

# --------------------------------------------------------- VII conclusion -----
rep(
    "The paper contributes a paired benchmark and a contrast-calibrated finite\n"
    "Born-basis correction. The\n"
    "paired, FFT-wrapped construction isolates frequency as the single experimental\n"
    "variable and reports every arm as a five-point error--frequency curve, so the\n"
    "boundary, its plateau and the trivial baseline are read from the same paired\n"
    "measurement. On top of it, a two-term Born anchor $aB_1+bB_2$ fitted by in-band\n"
    "least squares with no gradient training holds $r_{1}$ at \\AnchRatioLo--\\AnchRatioHi\\\n"
    "and the plateau \\AnchWinOut$\\times$ below the trained operator's, a depth-selected\n"
    "Born head reaches \\DAWinOut$\\times$ below it, and a learned residual restores\n"
    "in-band accuracy by \\BATwoWinIn$\\times$ while leaving the composite\n"
    "\\BATwoWinOut$\\times$ below the trained operator out of band.",
    "The paper contributes a paired benchmark and a depth-selected finite Born-basis\n"
    "correction. The construction fixes the medium, the incidence angle and the grid\n"
    "and moves only $f$, so arms are compared on matched scatterers rather than on\n"
    "independent draws, and every arm is reported as the same five-point\n"
    "error--frequency curve. Because the grid is fixed, physical frequency and points\n"
    "per wavelength co-vary in the primary sweep; the multi-resolution cross is what\n"
    "separates them within the tested range. On top of the benchmark, a two-term Born\n"
    "anchor $aB_1+bB_2$ fitted by in-band least squares with no gradient training holds\n"
    "$r_{1}$ at \\AnchRatioLo--\\AnchRatioHi\\ and ends \\AnchWinOut$\\times$ below the\n"
    "trained operator's plateau. Deepening the same construction to a depth-selected\n"
    "head is what carries the out-of-band result: it reaches \\DAWinOut$\\times$ below\n"
    "the trained operator's plateau, at the cost of one in-band least-squares fit and\n"
    "no gradient training. A learned residual on top of that head improves the\n"
    "composite's in-band error by \\BATwoWinIn$\\times$ against the trained operator\n"
    "(\\DAGainHeadIn$\\times$ against the head itself), while the composite stays\n"
    "\\BATwoWinOut$\\times$ below the trained operator out of band.",
    "VII contributions",
)

with io.open(P, "w", encoding="utf-8") as fh:
    fh.write(src)
for line in LOG:
    print("[ok]", line)
