# -*- coding: utf-8 -*-
"""Apply the pre-submission review fix list to submission/paper_en/main.tex.

Each replacement is written with single spaces and matched with \\s+ between
tokens, so the hand-wrapped source lines need not be reproduced exactly.  Every
pattern must match exactly once: a silent no-op is worse than a crash, because
the audit gates read the compiled PDF and a missed edit would survive as a
wrong sentence.
"""
import io
import re
import sys

P = "submission/paper_en/main.tex"
STATE = [io.open(P, encoding="utf-8").read()]


def apply(old, new, tag):
    pat = re.compile(r"\s+".join(re.escape(t) for t in old.split(" ")))
    n = len(pat.findall(STATE[0]))
    if n != 1:
        sys.exit("FAIL %-28s %d matches" % (tag, n))
    STATE[0] = pat.sub(lambda m: new, STATE[0], count=1)
    print("ok   %-28s" % tag)


# ---------------------------------------------------------------- D4-3 fontenc
apply(r"""\documentclass[journal]{IEEEtran}""",
      r"""\documentclass[journal]{IEEEtran}
\usepackage[T1]{fontenc}   % beramono is a T1 face.  Without T1 the log
                           % reports "OT1/fvm/m/n undefined" and \texttt falls
                           % back to the upright serif, which makes code
                           % identifiers and the repository URL print
                           % indistinguishably from body text.""",
      "D4-3 fontenc")

# ------------------------------------------------------------- D3-2 intro chain
apply(r"""where $\psi$ is the total field, $\psi_{\mathrm{inc}}$ the incident wave, $v$
the scattering contrast, $\kappa$ the complex wavenumber (loss tangent $\gamma>0$), defined in
\eqref{eq:kappa}, $G_{\kappa}$ the periodic Green function of the Helmholtz
operator, $\mathbf{x}$ the spatial coordinate, and $\Omega=\T^{2}$ the unit
torus on which the problem is posed. The free-space wavenumber counts wavelengths per domain length, $k=2\pi f$, and the complex wavenumber carries the loss tangent $\gamma>0$,""",
      r"""where $\psi$ is the total field, $\psi_{\mathrm{inc}}$ the incident wave, $v$
the scattering contrast, $\mathbf{x}$ the spatial coordinate, and
$\Omega=\T^{2}$ the unit torus on which the problem is posed. The kernel
$G_{\kappa}$ is the periodic Green function of the Helmholtz operator. The
free-space wavenumber counts wavelengths per domain length, $k=2\pi f$, and the
complex wavenumber carries the loss tangent $\gamma>0$,""",
      "D3-2 intro apposition")

# ---------------------------------------------------------------- D1-5 eight
apply(r"""it is established by elimination: eight further candidate mechanisms, from the
loss tangent to the label grid, are excluded one paired arm at a time.""",
      r"""it is established by elimination: eight further candidate mechanisms are
excluded one paired arm at a time, each against a single-ingredient
alternative.""",
      "D1-5 eight mechanisms")

# -------------------------------------------------------------- D1-4 families
apply(r"""The family
comparison then holds four families under one protocol,""",
      r"""The comparison
then holds four architectures drawn from three families under one protocol,""",
      "D1-4 four architectures")

# ------------------------------------------------------------------ D5 exhibit
apply(r"""A
single-wavenumber training set cannot
exhibit a band edge at all.""",
      r"""A
single-wavenumber training set cannot
show a band edge at all.""",
      "word: exhibit -> show")

# ---------------------------------------------------------------- D2-1 Omega
apply(r"""Let $\Omega=\T^{2}=[0,1)^{2}$ be the unit torus and let
$v\in\Ltwo(\Omega;\R_{\ge0})$ be the scatterer contrast. For a free-space
wavenumber $k=2\pi f$, where $f$ counts wavelengths per domain length, the
complex wavenumber is $\kappa=k\,(1+\mathrm{i}\gamma)$ (loss tangent $\gamma>0$). The periodic Green operator $\Gk$ has the symbol""",
      r"""Let $v\in\Ltwo(\Omega;\R_{\ge0})$ be the scatterer contrast. With the complex
wavenumber $\kappa=k(1+\mathrm{i}\gamma)$ of \eqref{eq:kappa}, the periodic Green
operator $\Gk$ has the symbol""",
      "D2-1 duplicate Omega")

# --------------------------------------------------------- D2-2 duplicate tail
apply(r"""That identity is a statement about the continuum symbol and does not survive
discretisation. On the $N\times N$ grid the symbol is sampled at
$|\boldsymbol{\xi}|^{2}=4\pi^{2}|\mathbf{n}|^{2}$, so the attainable norm is
$\max_{\mathbf{n}}|\kappa^{2}\widehat{G}_{\kappa}(\mathbf{n})|$ and does depend on
$k$: a grid mode sits exactly on the resonant circle only for particular grids,
and on the grid used here the attained norm runs from \PropLo\ at $f=\PropLoF$ to
\PropHighest, a spread of \PropSpread{} (Supplementary
Table~\siTab{tab:propnorm}). The discretised forward map is therefore not of
uniform conditioning across the test band, and the analysis uses attained norms
rather than the continuum identity.""",
      r"""That identity is a statement about the continuum symbol and does not survive
discretisation: on the $N\times N$ grid the symbol is sampled at
$|\boldsymbol{\xi}|^{2}=4\pi^{2}|\mathbf{n}|^{2}$, and a grid mode sits exactly on
the resonant circle only for particular grids. The attainable norm therefore
depends on $k$, so the discretised forward map is not of uniform conditioning
across the test band, and the analysis uses attained norms rather than the
continuum identity. The attained values are tabulated with the protocol, in
Section~\ref{sec:data}.""",
      "D2-2 duplicate propnorm")

# ------------------------------------------------------------------ D4-1 eqmap
apply(r"""Training minimises the per-sample relative $\Ltwo$ error of the reconstructed
total field,""",
      r"""Training minimises the per-sample relative $\Ltwo$ error of the total field
reconstructed by \eqref{eq:map},""",
      "D4-1 cite eq:map")

# --------------------------------------------------------------- D4-1 eqinput
apply(r"""The frequency channel is an
input encoding and nothing more:""",
      r"""The frequency channel of \eqref{eq:input} is an
input encoding and nothing more:""",
      "D4-1 cite eq:input")

# ------------------------------------------------------- D1-3 proposition name
apply(r"""Which field the
symbol refers to matters: the theorem's $\delta_{M}(\psi)$,
\eqref{eq:deltaM}, concerns the total field,""",
      r"""Which field the
symbol refers to matters: the proposition's $\delta_{M}(\psi)$,
\eqref{eq:deltaM}, concerns the total field,""",
      "D1-3 theorem -> proposition")

apply(r"""Two instances are used below: a band-limited predictor of the total field is
floored by $\sqrt{\delta_{M}(\psi)}$,""",
      r"""Two instances are used below: by Proposition~\ref{prop:bl} a band-limited
predictor of the total field is floored by $\sqrt{\delta_{M}(\psi)}$,""",
      "D1-3 cite Proposition 1")

# ------------------------------------------------------------------ D1-1 M<=4
apply(r"""and $M\le4$ is the regime in which truncation itself is what
moves the boundary.""",
      r"""and at $M\le4$ the truncation lifts the in-band floor until no locator
fires, so the boundary is no longer identifiable.""",
      "D1-1 M<=4 truncation")

# ------------------------------------------------------------------ D1-2 M<=4
apply(r"""Truncation
sets the in-band floor here, and below $M\approx4$ the boundary itself.""",
      r"""Truncation
sets the in-band floor here, and below $M\approx4$ it rises far enough that the
edge can no longer be separated from truncation.""",
      "D1-2 M<=4 floor")

# ----------------------------------------------------------- D4-4 three seeds
apply(r"""rather than an artefact of
the three-seed design.""",
      r"""rather than an artefact of
the \NumSeeds--\NumSeedsMax-seed design.""",
      "D4-4 three seeds")

# ------------------------------------------------------------- D4-2 section refs
apply(r"""The experiments are organised by role rather than by chronology. Section~V-A
states the observation:""",
      r"""The experiments are organised by role rather than by chronology. Section~\ref{sec:cliff}
states the observation:""",
      "D4-2 ref cliff")

apply(r"""Section~V-B asks whether the usual suspects (architecture, capacity, data,
mode budget) remove it. Section~V-C asks in what way the""",
      r"""Section~\ref{sec:probes} asks whether the usual suspects (architecture,
capacity, data, mode budget) remove it. Section~\ref{sec:spectrum} asks in what
way the""",
      "D4-2 ref probes")

apply(r"""Sections~V-D and V-E then test an analytic correction and the""",
      r"""Sections~\ref{sec:borncorr} and~\ref{sec:resid} then test an analytic
correction and the""",
      "D4-2 ref borncorr")

# ------------------------------------------------------------ D3-1 V-D clauses
apply(r"""Let $B_1$ and $B_2$ be the first
two Born corrections of the incident field, computable by FFT at any frequency from the incident field alone, with no linear solve; the two coefficients are then calibrated on in-band reference pairs, and no solve at a target frequency enters; the calibration does consume \AnchNFit{} in-band reference solves, which is the method's data cost.""",
      r"""Let $B_1$ and $B_2$ be the first
two Born corrections of the incident field. Both are computable by FFT at any
frequency from the incident field alone, with no linear solve. The two
coefficients are then calibrated on in-band reference pairs, so no solve at a
target frequency enters. The calibration does consume \AnchNFit{} in-band
reference solves, which is the method's data cost.""",
      "D3-1 V-D semicolons")

# ------------------------------------------------------------- D2-3 V-B splits
apply(r"""(Supplementary Figure~\siFig{fig:arch}). Within the tested ranges, capacity, data and mode budget move only the in-band
floor:""",
      r"""(Supplementary Figure~\siFig{fig:arch}).

Within the tested ranges, capacity, data and mode budget move only the in-band
floor:""",
      "D2-3 V-B split 1")

apply(r"""since it leaves the
locator unchanged at every budget above $M=4$. Training-band width is the
one intervention that""",
      r"""since it leaves the
locator unchanged at every budget above $M=4$.

Training-band width is the one intervention that""",
      "D2-3 V-B split 2")

# ------------------------------------------------------------- D2-3 V-C split
apply(r"""inside the training band the error lies below that curve at every $M$ plotted,
\MeasInEight\ against \SolFracInEight\ at $M=8$. The budget does constrain""",
      r"""inside the training band the error lies below that curve at every $M$ plotted,
\MeasInEight\ against \SolFracInEight\ at $M=8$.

The budget does constrain""",
      "D2-3 V-C split")

# ---------------------------------------------------------- D2-4 conclusion r1
apply(r"""$r_{1}=\varepsilon(5)/\varepsilon(4)$ runs from \CliffLo{} to \CliffHi.""",
      r"""$r_{1}=\varepsilon(5)/\varepsilon(4)$ runs from \CliffLo{} to \CliffHi{} on the
arms where the ratio is identifiable.""",
      "D2-4 conclusion r1")

# ---------------------------------------------------------------- D5-1 Fig. 1
apply(r"""Bars, $\pm1$ SD across training seeds,
not media; ring, band edge.""",
      r"""Bars, $\pm1$ SD over seeds not media,
shorter than the markers; ring, band edge.""",
      "D5-1 Fig.1 caption")

# ---------------------------------------------------------------- D5-2 Fig. 5
apply(r"""(a) Plateau against depth; at 1.00 non-monotone past $M=\DATurnM{}$,
refused order absent; hollow squares mark the in-band choice, not the test
optimum. (b) $v_{\max}=0.25$: the head removes the plateau and the residual
sharpens the in-band fit; bars, SD over seeds.""",
      r"""(a) At $v_{\max}=1.00$ the plateau turns over past $M=\DATurnM{}$, so the
selected depth is tied with the test optimum, not better than it; hollow squares
mark that choice. (b) At $v_{\max}=0.25$ the head removes the plateau and the
residual sharpens the in-band fit; bars, SD over seeds.""",
      "D5-2 Fig.5 caption")

io.open(P, "w", encoding="utf-8", newline="\n").write(STATE[0])
print("written", P)
