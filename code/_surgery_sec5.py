# -*- coding: utf-8 -*-
"""One-off surgery: restructure Section V into five subsections.

Target order
  A  cross-frequency error transition and plateau      (old V-A minus spectra)
  B  controlled probes of the generalization boundary  (old V-B minus anchor)
  C  spectral and scattered-field diagnostics          (old V-A4)
  D  finite Born-basis correction                      (old V-B1 + old V-C)
  E  residual learning on top of the Born head         (old V-D)
"""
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


# --------------------------------------------------------- Section V intro ---
rep(
    "The experiments are organised by role rather than by chronology:\n"
    "characterisation of the error--frequency curve and of its boundary and plateau,\n"
    "mechanism probes by controlled comparison, and excluded mechanisms together\n"
    "with the checks that the phenomena are not artefacts of the grid or of the\n"
    "synthetic medium.",
    "The experiments are organised by role rather than by chronology. Section~V-A\n"
    "states the observation: how the error curve moves as the test frequency leaves\n"
    "the training band. Section~V-B asks whether the usual suspects --- architecture,\n"
    "capacity, data, mode budget --- remove it. Section~V-C asks in what way the\n"
    "prediction fails. Sections~V-D and V-E then test an analytic correction and the\n"
    "network on top of it, in that order.",
    "Section V roadmap",
)

# ------------------------------------------------------------- V-A retitle ---
rep(
    "\\subsection{Characterising the error curve, its boundary and its plateau}\n"
    "The first block is the primary result: on the strictly delimited periodic\n"
    "Lippmann--Schwinger benchmark the relative $L_2$\n"
    "error curve rises slowly in band, steps at the training edge, and plateaus at\n"
    "the trivial baseline; the block quantifies the boundary and the plateau and\n"
    "separates the plateau from a band-limitation artefact.",
    "\\subsection{Cross-frequency error transition and plateau}\n"
    "The first block is the primary result: on the strictly delimited periodic\n"
    "Lippmann--Schwinger benchmark the relative $L_2$ error curve rises slowly in\n"
    "band, steps at the training edge, and plateaus at the trivial baseline. The\n"
    "block quantifies the three statistics the rest of the paper uses and states\n"
    "what the plateau sits on.",
    "V-A retitle",
)

# ------------------------------------------------------ power-law paragraph ---
rep(
    "A power-law exponent is not reported: over all\n"
    "$f>f_{\\mathrm{train}}$ the fit is dominated by the plateau and returns\n"
    "$\\alpha\\in[\\AlphaLo,\\AlphaHi]$, including negative values, whereas confined to the\n"
    "two grid points that bracket the rise it gives $\\alpha\\approx\\AlphaEdge$, and an\n"
    "exponent that moves by more than an order of magnitude with the fit window is not\n"
    "a property of the model. The benchmark reports, per arm, the location\n"
    "$f^{\\star}$, the height $r_{1}$ and the plateau $\\varepsilon_{\\infty}$: the first test\n"
    "frequency whose mean error exceeds $6\\,\\varepsilon(4)$, with the multiple $6$ a\n"
    "stated choice rather than a fitted quantity, and an arm that never crosses\n"
    "reported as \\texttt{n/a}. On the reference arm the error is already\n"
    "$\\varepsilon(4.25)=\\RefEpsFirst$, with $\\varepsilon(4)=\\RefEpsEdge$ so\n"
    "$r_{\\mathrm{edge}}=\\RefEdgeRatio$, and the onset window on this grid is\n"
    "$[4,4.25]$. Both ratios are read on seed means; the abstract quotes\n"
    "$r_{1}$, and Table~\\ref{tab:cross} prints both so the two cannot be\n"
    "mistaken for one another.",
    "A power-law exponent is not reported. Over all $f>f_{\\mathrm{train}}$ the fit is\n"
    "dominated by the plateau and returns $\\alpha\\in[\\AlphaLo,\\AlphaHi]$, including\n"
    "negative values, whereas confined to the two grid points that bracket the rise it\n"
    "gives $\\alpha\\approx\\AlphaEdge$; an exponent that moves by more than an order of\n"
    "magnitude with the fit window is not a property of the model, so the benchmark\n"
    "reports locators instead (Supplementary Figure~\\siFig{figS:scaling}). The per-arm\n"
    "report is the triplet --- location $f^{\\star}$, one-unit height $r_{1}$, plateau\n"
    "$\\varepsilon_{\\infty}$ --- with $f^{\\star}$ the first test frequency whose mean error\n"
    "exceeds $6\\,\\varepsilon(4)$, the multiple $6$ a stated choice rather than a fitted\n"
    "quantity, and an arm that never crosses reported as \\texttt{n/a}. On the reference\n"
    "arm the error is already $\\varepsilon(4.25)=\\RefEpsFirst$ against\n"
    "$\\varepsilon(4)=\\RefEpsEdge$, so $r_{\\mathrm{edge}}=\\RefEdgeRatio$ and the onset\n"
    "window on this grid is $[4,4.25]$. Both ratios are read on seed means; the abstract\n"
    "quotes $r_{1}$, and Table~\\ref{tab:cross} prints both so that the two cannot be\n"
    "mistaken for one another.",
    "power-law paragraph compressed",
)

# ------------------------------------------- plateau vs band-limit sentence ---
rep(
    "The out-of-band error is therefore dominated by a\n"
    "failure to predict the scattered field, not by an inability to represent\n"
    "high-frequency content within a band limit. The energy ratio\n"
    "$\\|\\hat u\\|_2/\\|u\\|_2$, reported below, separates a correction collapsed toward\n"
    "zero from one present but phase-incoherent.",
    "The proximity of the out-of-band error to this baseline indicates that the\n"
    "predicted scattered-field correction becomes ineffective beyond the training\n"
    "band. That does not by itself exclude spectral-resolution effects, but it does\n"
    "mean the plateau cannot be read as the approximation error of a fixed\n"
    "Fourier-mode budget alone; the budget is tested on its own in\n"
    "Section~\\ref{sec:spectrum}. The energy ratio $\\|\\hat u\\|_2/\\|u\\|_2$, reported\n"
    "there, separates a correction collapsed toward zero from one present but\n"
    "phase-incoherent.",
    "plateau sentence softened",
)

# ------------------------------------------------------------- move blocks ---
iS = src.find("\\subsubsection{Spectral mechanism}\n\\label{sec:spectrum}\n")
iB = src.find("\\subsection{Mechanism probes by controlled comparison}\n")
iA = src.find(
    "\\subsubsection{A four-parameter construction is consistent with the factorisation}\n"
)
iD = src.find(
    "\\subsection{How much of the anchor's plateau is truncation error}\n"
    "\\label{sec:depth}\n"
)
for name, idx in (("spectral", iS), ("probes", iB), ("anchor", iA), ("depth", iD)):
    if idx < 0:
        sys.exit("[FAIL] block %s not found" % name)
if not (iS < iB < iA < iD):
    sys.exit("[FAIL] blocks are not in the expected order")

head = src[:iS]
S = src[iS:iB]
B = src[iB:iA]
A = src[iA:iD]
tail = src[iD:]
LOG.append("blocks cut")

# ------------------------------------------------------------ block titles ---
S = S.replace(
    "\\subsubsection{Spectral mechanism}\n\\label{sec:spectrum}\n",
    "\\subsection{Spectral and scattered-field diagnostics}\n\\label{sec:spectrum}\n"
    "Two questions are separated here: whether the reference field carries more\n"
    "energy outside a prescribed band as the frequency rises, and how the predicted\n"
    "scattered field fails once the model is out of band. They have different\n"
    "answers and are measured on different objects.\n",
    1,
)
B = B.replace(
    "\\subsection{Mechanism probes by controlled comparison}\n\\label{sec:probes}\n",
    "\\subsection{Controlled probes of the generalization boundary}\n\\label{sec:probes}\n",
    1,
)
A = A.replace(
    "\\subsubsection{A four-parameter construction is consistent with the factorisation}\n",
    "\\subsubsection{The two-term Born anchor}\n",
    1,
)
A = A.replace(
    "Three Born constructions appear in this section and the next. They are scored",
    "Three Born constructions appear in this part of the paper. They are scored",
    1,
)
tail = tail.replace(
    "\\subsection{How much of the anchor's plateau is truncation error}\n"
    "\\label{sec:depth}\n"
    "\\label{sec:deep}\n",
    "\\subsubsection{Depth selection: how much of the plateau is truncation error}\n"
    "\\label{sec:depth}\n"
    "\\label{sec:deep}\n",
    1,
)

# --------------------------------------------- probes: scope and lead-out -----
B = B.replace(
    "Capacity, data and mode budget move only the in-band\n"
    "floor:",
    "Within the tested ranges, capacity, data and mode budget move only the in-band\n"
    "floor:",
    1,
)
B = B.replace(
    "One ingredient is therefore left standing: the frequency dependence the\n"
    "representation carries. The construction below supplies it analytically, and it\n"
    "is the last controlled comparison in this section.",
    "One ingredient is therefore left standing: the frequency dependence the\n"
    "representation carries. Section~\\ref{sec:borncorr} supplies it analytically and\n"
    "asks what it buys out of band.",
    1,
)

# ------------------------------------------------ depth: contraction factor ---
tail = tail.replace(
    "That crossing decides how the depth is read: below\n"
    "it the fit truncates a convergent series, above it the same least-squares fit is\n"
    "an asymptotic summation whose error need not fall monotonically.",
    "The empirical contraction factor is a diagnostic of how the depth behaves, not a\n"
    "spectral-radius estimate and not a convergence proof: it does not establish that\n"
    "the Born series converges below the crossing or diverges above it. What it does\n"
    "establish is a change of character --- at $v_{\\max}=1.00$ the plateau does not\n"
    "fall monotonically with depth --- so the selected order is reported as an\n"
    "in-band-validation-selected finite depth rather than as a theoretically optimal\n"
    "truncation order.",
    1,
)

D_HEAD = (
    "\\subsection{Finite Born-basis correction}\n"
    "\\label{sec:borncorr}\n"
    "A finite Born expansion is the obvious analytic carrier of the frequency\n"
    "dependence the previous section leaves standing, and it can be calibrated on\n"
    "in-band reference pairs alone. The two questions below are answered in order:\n"
    "whether a fixed low-order basis already suppresses the step, and how far the\n"
    "plateau falls when the expansion depth is chosen rather than fixed.\n\n"
)

src = head + B + S + D_HEAD + A + tail
LOG.append("Section V reassembled")

with io.open(P, "w", encoding="utf-8") as fh:
    fh.write(src)
for line in LOG:
    print("[ok]", line)
