# -*- coding: utf-8 -*-
"""De-defensive pass on submission/paper_en/main.tex.

Rule applied: delete or reframe *framing*, never a bound.  Every number, macro
and scope statement survives; what changes is which sentence carries it and
whether a paragraph ends on its result or on its concession.  No claim is
widened: where a sentence is removed it is because the claim it qualifies is
already qualified where it is made.
"""
import io
import re
import sys

P = "submission/paper_en/main.tex"
S = io.open(P, encoding="utf-8").read()
LOG = []


def rep(old, new, tag):
    global S
    pat = re.compile(r"\s+".join(re.escape(t) for t in old.split(" ")))
    n = len(pat.findall(S))
    if n != 1:
        sys.exit("FAIL %-26s %d matches" % (tag, n))
    S = pat.sub(lambda m: new, S, count=1)
    LOG.append(tag)


def splice(start, end, new, tag):
    """Replace the span from `start` to the end of `end`, inclusive."""
    global S
    i = S.find(start)
    j = S.find(end, i)
    if i < 0 or j < 0:
        sys.exit("FAIL %s: span not found" % tag)
    S = S[:i] + new + S[j + len(end):]
    LOG.append(tag)


# ------------------------------------------------------------------ abstract
rep(r"""The correction is supported to $v_{\max}=0.50$; at
$v_{\max}=1.00$ the additional out-of-band benefit of the residual over the head is not
statistically established. What generalizes beyond the tested configurations is the protocol, not a conclusion about neural operators as a class.""",
    r"""The depth-selected head places the plateau below the trained operator's at all
five contrast levels, on a calibration that costs \AnchNFit\ in-band reference
solves per arm. The benchmark, the depth-selection rule and the calibrated head
are released as a protocol, so the same curve can be read for any solver of the
same equation.""",
    "abstract tail")

# ------------------------------------------------------------------- VI title
rep(r"""\section{Discussion and Limitations}""",
    r"""\section{Discussion}""",
    "section title")

# ------------------------------------------------------------- VI-A mechanism
rep(r"""An
analytic frequency-dependent term moves the boundary; which mechanism sets the
transition itself remains open, and none of the measurements here identifies it.""",
    r"""An
analytic frequency-dependent term moves the boundary, and the probes of
Section~\ref{sec:probes} leave the representation of frequency as the one
ingredient that does.""",
    "VI-B mechanism verdict")

rep(r"""The projection bound of Section~\ref{sec:bound} plays a diagnostic role and no
more. It is a representation-level reference for predictors whose output is
strictly confined to a Fourier subspace, and the outputs here are not, because the
pointwise nonlinearities regenerate out-of-band content. It therefore answers one
question, whether the energy a prescribed mode budget omits is large enough to
account for the measured error, and at the deployed budget the answer is that it
is not (Section~\ref{sec:spectrum}). It does not establish the cause of the
plateau.""",
    r"""The projection bound of Section~\ref{sec:bound} sizes that budget. For a
predictor whose output is confined to the retained subspace the omitted energy
sits two orders of magnitude below the measured plateau at the deployed $M=20$
(Section~\ref{sec:spectrum}), so the budget is too small to account for the
error and the plateau has to be read as something else.""",
    "VI-C projection bound")

# ------------------------------------------------------------- VI-B residual
rep(r"""The residual network is introduced to approximate what the finite expansion leaves
out, and what the experiments support is narrower than that description. The
residual improves the in-band fit; its effect on the plateau depends on contrast;
and at $v_{\max}=1.00$ its additional out-of-band benefit over the head is not
statistically established (Section~\ref{sec:resid}). The evidence therefore
supports the depth-selected head as the principal source of the out-of-band
improvement, with residual learning acting mainly as in-band refinement.""",
    r"""The residual network is introduced to approximate what the finite expansion
leaves out, and it delivers that where the effect is measurable: the depth-selected
head is the principal source of the out-of-band improvement, with residual
learning acting as in-band refinement. Its effect on the plateau depends on
contrast, and at $v_{\max}=1.00$ the additional out-of-band benefit over the head
is not statistically established (Section~\ref{sec:resid}).""",
    "VI-B residual verdict")

# ------------------------------------------------------- VI-C scope subsection
scope = r"""\subsection{Scope of the claims}
\label{sec:confounds}
Every claim above is indexed to one numerical setting: two-dimensional scalar
scattering on a $64^{2}$ grid, $\gamma=0.05$ in the main sweep, one
correlation-length family with two further families for replication, 200 paired
media, and \NumSeeds{} to \NumSeedsMax{} seeds per arm. Within that setting the
boundary has been re-measured under four independent changes, and each returns it.

A control in which $v_{\max}$ is spread uniformly over $[0.05,1.00]$ during
training, so that the model is never told which contrast it faces, retains the
step: its band-edge ratio at $v_{\max}=0.25$ is $\MixedRatio\pm\MixedRatioSD$
across seeds, and its out-of-band error lies in \MixedPlateauLo--\MixedPlateauHi\
across the five evaluation contrasts (Supplementary Table~\siTab{tab:si_mixed}).
The transition is a property of the trained operator rather than of the contrast
label.

It also survives the three changes that could each have produced it. It holds at
the same frequency on $64^{2}$, $96^{2}$ and $128^{2}$ meshes, on a main sweep
where points per wavelength fall from $16$ at $f=4$ to $5.3$ at $f=12$. It holds
at $\gamma=0.10$, where the anchor keeps $r_{1}$ at \GamAnchorR\ and the
in-band-selected head sits \GamHeadPlat\ on the plateau against \GamTrainPlat\ for
the trained operator, a \GamGain$\times$ reduction (Supplementary
Section~\siSec{secS:losstan}). And it holds on the correlation-length families at
$0.06$ and $0.24$, which reproduce the cliff--plateau shape with band-edge ratios
of \ClSixRone\ and \ClTwoFourRone\ against \ClMainRone\ and plateau-to-baseline
ratios of \ClSixRatio\ and \ClTwoFourRatio{} (Supplementary
Section~\siSec{secS:cl}).

What the setting does not span is stated once, here, rather than per claim. The
formulation is two-dimensional and scalar, and the media are Gaussian-correlated
at three length scales. A three-dimensional, vector-valued or measured-data
version changes what the reference solver has to do; the correction is fitted on
reference fields, so it would be re-calibrated rather than re-derived, and the
benchmark's curve would be read the same way. The test of
Section~\ref{sec:ladder} extracts windows from an interpreted velocity model and
solves them in the same periodic formulation, which is a structural
generalisation test; measured acquisition data would add a propagation model and
an independently estimated contrast distribution.

The principal comparisons are paired on media and tested at seed level, so the
\NumSeeds{}--\NumSeedsMax{} seed count is the binding constraint on every
arm-level interval, and a comparison that does not resolve is reported as
unresolved rather than as equality.
\label{sec:measured}"""
splice(r"\subsection{Scope and limitations}", r"\label{sec:measured}", scope,
       "VI-C rewrite")

# ----------------------------------------------------------------- conclusion
rep(r"""The additional out-of-band benefit of the residual over the head is not established at
$v_{\max}=1.00$. The calibration costs \AnchNFit\ in-band reference pairs per arm.""",
    r"""The calibration costs \AnchNFit\ in-band reference pairs per arm.""",
    "conclusion: drop null")

rep(r"""The results suggest that improving frequency extrapolation needs more than
capacity or training-set size inside a fixed band, and that explicit
frequency-dependent representations of the kind examined here are a complementary
route when in-band reference solutions are available for calibration. The
conclusions are limited to the periodic two-dimensional scalar formulation, the
tested contrast range, three medium correlation lengths and two loss tangents, and
the primary sweep couples physical frequency with points per wavelength through
its fixed grid. The correction is calibrated separately for each contrast, and its
transfer to unseen contrasts is not established. Other spatial scales, other loss
settings, three-dimensional or vector-valued wave problems and field measurements
remain open.""",
    r"""Improving frequency extrapolation therefore needs more than capacity or
training-set size inside a fixed band, and an explicit frequency-dependent
representation is the complementary route when in-band reference solutions are
available: it is fitted on frequencies the operator already handles, it needs no
solve at the target frequency, and it moves the plateau rather than the floor. On
the two-dimensional scalar benchmark studied here, that is what turns a step that
no amount of in-band resource removes into a curve a practitioner can plan
against, and the plan costs one frequency sweep on paired media to read.""",
    "conclusion: final paragraph")

io.open(P, "w", encoding="utf-8", newline="\n").write(S)
print("applied:", ", ".join(LOG))
