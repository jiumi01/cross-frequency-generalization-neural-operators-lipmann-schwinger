# -*- coding: utf-8 -*-
"""One-off surgery: restructure Sections III and IV of the English body.

Section III keeps only the problem statement (notation, operator, discretisation,
learning problem, representation bound).  All numerical-reliability material moves
to Section IV, which is reorganised into six subsections.  Every replacement is
asserted to occur exactly once, so a silent mismatch cannot pass.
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


# ---------------------------------------------------------------- preamble ---
rep(
    "\\newtheorem{Theorem}{Theorem}\n\\newtheorem{Remark}{Remark}\n",
    "\\newtheorem{Theorem}{Theorem}\n"
    "\\newtheorem{Proposition}{Proposition}\n"
    "\\newtheorem{Remark}{Remark}\n",
    "preamble: Proposition environment",
)

# ------------------------------------------- III-D leaves Section III --------
start_anchor = (
    "\n\\subsection{Numerical reliability of the reference and of the plateau}\n"
    "\\label{sec:gridstudy}\n"
)
i = src.find(start_anchor)
if i < 0:
    sys.exit("[FAIL] III-D header not found")
j = src.find("\\input{gen_tab_cross}\n\n", i)
if j < 0:
    sys.exit("[FAIL] cross table not found after III-D")
src = src[:i] + "\n" + src[j + len("\\input{gen_tab_cross}\n\n"):]
LOG.append("III-D removed from Section III")

# ------------------------------------------------ III learning problem -------
old_learn = r"""\subsection{Learning problem}
We learn a map
\begin{equation}
\Phi_{\theta}: (v,\ \psi_{\mathrm{inc}},\ f)\;\longmapsto\;\psi ,
\label{eq:map}
\end{equation}
parameterised so that the output of \eqref{eq:map} is produced as
$\hat\psi=\psi_{\mathrm{inc}}+u_{\theta}$ with $u_{\theta}$ the predicted
scattered field. The training loss is the per-sample relative $\Ltwo$ error
\begin{equation}
\mathcal{L}(\theta)
= \mathbb{E}\Bigl[\,
\frac{\lVert \hat\psi_{\theta}-\psi\rVert_{2}}
     {\lVert \psi\rVert_{2}}
\Bigr],
\label{eq:loss}
\end{equation}
where $\theta$ collects the network weights, $\lVert\cdot\rVert_{2}$ is the
discrete $\ell^{2}$ norm over the $N\times N$ grid, and the expectation is
taken over the training distribution of $(v,\psi_{\mathrm{inc}},f)$. The
reported metric is exactly \eqref{eq:loss} evaluated on held-out
scatterers."""

new_learn = r"""\subsection{Learning problem}
\label{sec:learn}
We learn a neural operator whose output is the \emph{scattered} field, the total
field being reconstructed from it:
\begin{equation}
\hat u_{\theta}=\Phi_{\theta}(v,\ \psi_{\mathrm{inc}},\ f),
\qquad
\hat\psi_{\theta}=\psi_{\mathrm{inc}}+\hat u_{\theta}.
\label{eq:map}
\end{equation}
Training minimises the per-sample relative $\Ltwo$ error of the reconstructed
total field,
\begin{equation}
\mathcal{L}(\theta)
= \mathbb{E}_{(v,\psi_{\mathrm{inc}},f)\sim\mathcal{D}_{\mathrm{train}}}
\Bigl[\,
\frac{\lVert \hat\psi_{\theta}-\psi\rVert_{2}}
     {\lVert \psi\rVert_{2}}
\Bigr],
\label{eq:loss}
\end{equation}
where $\theta$ collects the network weights, $\mathcal{D}_{\mathrm{train}}$ is the
training distribution, and $\lVert\cdot\rVert_{2}$ is the discrete $\ell^{2}$ norm
over the $N\times N$ grid. One functional is used throughout: \eqref{eq:loss}
trains each model, selects its checkpoint on validation media, and is the
quantity reported on held-out scatterers, so no arm is chosen on a metric
different from the one it is scored by. The input representation, the
architectures and the training protocol are specified in
Section~\ref{sec:arch}."""

rep(old_learn, new_learn, "III learning problem")

# ------------------------------------------------ III representation bound ----
old_bound = r"""\subsection{A band-limitation lower bound}
\label{sec:bound}
Let $\Pm$ denote the orthogonal projection onto the trigonometric polynomials on
the $N\times N$ grid whose mode indices satisfy
$|n_{1}|\le M$ and $|n_{2}|\le M$, and define the \emph{out-of-band energy
fraction} of any target field $g$ on the grid,
\begin{equation}
\delta_{M}(g)
= \frac{\lVert (I-\Pm)g\rVert_{2}^{2}}{\lVert g\rVert_{2}^{2}},
\label{eq:deltaM}
\end{equation}
where $I$ is the identity and $\lVert\cdot\rVert_{2}$ the discrete
$\ell^{2}$ norm. A predictor whose output lies in the $M$-band therefore has a
floor: its squared error is at least $\delta_{M}(g)\,\lVert g\rVert_{2}^{2}$
pointwise, so its \emph{relative} error is at least $\sqrt{\delta_{M}(g)}$ at
every realisation, because the part of $g$ outside the band is orthogonal to
everything such a predictor can produce. Two instances are used below: a
band-limited predictor of the total field $\psi$ is floored by
$\sqrt{\delta_{M}(\psi)}$, and a band-limited predictor of the scattered field
$u=\psi-\psi_{\mathrm{inc}}$ is floored by $\sqrt{\delta_{M}(u)}$. The
statement, the proof and its measurability conditions are in Supplementary
Section~\siSec{secS:blproof}.

The bound has to be read with its scope. It constrains what any predictor
restricted to the $M$-band can represent, whatever its parameters or its
training, and it says nothing about optimisation. FNO is not strictly
band-limited, because its pointwise nonlinearities regenerate out-of-band
content, so the bound does not apply to it and nothing here proves that spectral
truncation causes the boundary; the mode sweep separates the two and the
comparison with FNO stays empirical. The measured $\delta_{M}(u)$ grows with
$f$ on the test grid; that growth is an observation rather than a consequence of
the bound, and it is reported with the energy measurements of Supplementary
Section~\siSec{secS:modebudget}."""

new_bound = r"""\subsection{A representation lower bound for band-limited predictors}
\label{sec:bound}
Let $\Pm$ denote the orthogonal projection onto the trigonometric polynomials on
the $N\times N$ grid whose mode indices satisfy $|n_{1}|\le M$ and $|n_{2}|\le M$,
and define the \emph{out-of-band energy fraction} of a field $g$ on the grid,
\begin{equation}
\delta_{M}(g)
= \frac{\lVert (I-\Pm)g\rVert_{2}^{2}}{\lVert g\rVert_{2}^{2}},
\label{eq:deltaM}
\end{equation}
with $I$ the identity and $\lVert\cdot\rVert_{2}$ the discrete $\ell^{2}$ norm.

\begin{Proposition}[Lower bound for strictly band-limited predictors]
\label{prop:bl}
Let $\hat\psi$ be the output of any predictor whose output satisfies
$\Pm\hat\psi=\hat\psi$. Then, at every realisation,
\begin{equation}
\frac{\lVert\hat\psi-\psi\rVert_{2}}{\lVert\psi\rVert_{2}}
\;\ge\;\sqrt{\delta_{M}(\psi)} .
\label{eq:bl_rel}
\end{equation}
\end{Proposition}
\begin{proof}
Since $\Pm\hat\psi=\hat\psi$ and $\Pm$ is self-adjoint and idempotent,
$\hat\psi$ is orthogonal to $(I-\Pm)\psi$, so
$\lVert\hat\psi-\psi\rVert_{2}^{2}
=\lVert\hat\psi-\Pm\psi\rVert_{2}^{2}+\lVert(I-\Pm)\psi\rVert_{2}^{2}
\ge\lVert(I-\Pm)\psi\rVert_{2}^{2}$.
Dividing by $\lVert\psi\rVert_{2}^{2}$ and taking the square root gives
\eqref{eq:bl_rel}. The square root is part of the statement: dividing the squared
inequality by $\lVert\psi\rVert^{2}_{2}$ yields the bound on the \emph{squared}
relative error, and passing to the error itself requires it.
\end{proof}

Two instances are used below: a band-limited predictor of the total field is
floored by $\sqrt{\delta_{M}(\psi)}$, and the predictors of this paper output the
scattered field, so the relevant floor is $\sqrt{\delta_{M}(u)}$ with
$u=\psi-\psi_{\mathrm{inc}}$. The measurability conditions on $\delta_{M}$ and the
full statement are in Supplementary Section~\siSec{secS:blproof}.

The proposition is a statement about \emph{representation}, and its scope is
narrow by construction. It bounds what any predictor restricted to the $M$-band
can express, whatever its parameters and whatever its training, and it says
nothing about optimisation. A standard FNO is not strictly band-limited, because
its pointwise nonlinearities regenerate components outside the retained modes, so
the proposition does not apply to it and nothing here proves that spectral
truncation causes the observed boundary; the mode-budget sweep separates the two
and the comparison against FNO stays empirical. Nor does the proposition predict
the frequency dependence of $\delta_{M}(u)$: the growth of the measured
out-of-band fraction with $f$ is an observation, reported with the energy
measurements of Supplementary Section~\siSec{secS:modebudget}. What the bound
supplies is a data-side scale against which a prescribed spectral budget can be
sized."""

rep(old_bound, new_bound, "III representation bound")

# ------------------------------------------------------ Section IV rebuild ---
sec_start = src.find("\\subsection{Data generation and paired design}")
if sec_start < 0:
    sys.exit("[FAIL] IV-A header not found")
sec_end = src.find(
    "\n% ===========================================================================\n"
    "\\section{Experiments}",
    sec_start,
)
if sec_end < 0:
    sys.exit("[FAIL] end of Section IV not found")

NEW_IV = r"""\subsection{Benchmark configuration and paired data design}
\label{sec:data}
Contrasts are smooth Gaussian-correlated random fields with correlation length
$\ell=\ContrastCorrLen$ (domain units), mapped to $[0,v_{\max}]$, where $v_{\max}$
is the maximum contrast value of the field; the incidence angle is uniform on
$[0,2\pi)$. Five fixed-contrast arms $v_{\max}\in\{0.05,0.10,0.25,0.50,1.00\}$
isolate contrast, and within an arm the frequency band is the only variable.
Unless stated otherwise the training band is $f\in[1,4]$ and the test frequencies
are $f\in\{\TestFreqList\}$, i.e.\ \NumOutBandFreq\ frequencies strictly outside
the training band together with in-band reference points.

The design is paired rather than resampled. The random draw is ordered as
$(v_{\max},\vartheta,f)$ and only $f$ is resampled when the frequency band
changes, so training sets for different bands share the \emph{same} scatterers and
the test grid reuses one set of scatterers at all \NumTestFreq\ frequencies. The
pairing is verified per cell rather than in distribution: the scatterer and the
incidence angle are stored as a digest per cell, and each contrast returns a
single distinct digest for $v$ and a single one for $\vartheta$ across all
\NumTestFreq\ test frequencies. This is what makes a per-frequency difference in
error readable as a frequency effect rather than as a difference between two
independent draws of media.

The pairing also stops at the model. The trivial baseline that every plateau is
read against is recomputed on these same media rather than taken from the larger
spectral draw, because the two differ by up to \BaselinePairedMax\%, the size of
the effects the paper interprets.

The one quantity the design cannot hold fixed is the number of grid points per
wavelength. The primary sweep runs on $64^{2}$, so $q=N/f$ falls from about $43$
at $f=1.5$ to $5.3$ at $f=12$: physical frequency and spatial sampling density
co-vary in the main sweep, and no result below is read as having separated them.
The interaction is examined directly, by the multi-resolution evaluation of
Section~\ref{sec:crossres}.

Each arm's cache holds \ArmCacheSamples\ samples; the first \NumTrainSamples\ are
used for training, the next \NumValSamples\ are held out for validation and drawn
from \emph{disjoint} scatterers, and the remaining \ArmCacheUnused\ are drawn by
no arm, the cache being written in 512-sample blocks (Supplementary
Table~\siTab{tab:split} accounts for every sample).

The two 512-sample in-band blocks that fit and validate the depth-selected Born
head are a prefix of that training partition, not an independent draw, and the
distinction matters. They are disjoint from each other and from the held-out test
media, but the FNO has seen them during training: the head is fitted, and its
depth selected, on data inside the FNO's training distribution. The head's
validation block is used only to choose the expansion depth $M$; every error
reported for the head and for the head-plus-residual arms is computed on the same
held-out media as every other arm.

The seeds per arm vary the initialisation and the batch order and nothing else;
the \NArmsAtMax\ arms the headline claims rest on carry \NumSeedsMax\ of them,
namely the five contrast arms, the head-only and head-plus-residual arms at
$v_{\max}=0.25$, and the residual arms at $v_{\max}=0.50$ and $1.00$, and the
remaining arms carry \NumSeeds. The cache, and therefore every medium, is
identical across seeds. The test draw is seeded by the contrast arm, so it is
identical across seeds and architectures and differs between arms; a model is
never scored on a medium it trained on.

The five contrasts also order the arms by interaction strength. With $\gamma=0.05$
the continuum propagator norm is $(1+\gamma^{2})/(2\gamma)=\PropNominal$, the norm
attained on the grid runs from \PropLo\ to \PropHighest{} (Supplementary
Table~\siTab{tab:propnorm}), and the ratio $\chi_{\mathrm{scale}}=v_{\max}/(2\gamma)$
ranges over $[0.5,10]$. $\chi_{\mathrm{scale}}$ is used in that ordering sense
only: it is not a convergence criterion for the Born series, whose convergence
depends on the spectrum of the full scattering operator and not on the contrast
amplitude alone.

\subsection{Reference solver and numerical reliability}
\label{sec:solverrel}
Reference fields come from an FFT-based batched Bi-CGSTAB solver written
independently of the learning pipeline: it applies the discrete operator through
Fourier-domain matrix--vector products of the form \eqref{eq:discrete} and never
forms a dense matrix. Three checks establish how well the discrete systems are
solved. On a $10\times10$ grid the iterative solution matches a dense direct solve
to \DenseDiff\ over six independent media (Supplementary
Figure~\siFig{figS:solver}a). The \emph{distribution} of the honest residual, not
only its maximum, is retained for the whole generation campaign, and re-solving
every field from the shipped inputs alone keeps it inside the $10^{-9}$ gate, so
the limit there is the archive's storage precision rather than the solve
(Supplementary Section~\siSec{secS:precision}). The batch safeguard is checked on
its own as well: the batch shares one iteration loop, so a sample that has already
converged keeps entering the scalar coefficients $\rho,\alpha,\omega$ that every
other sample uses, and once its residual sits at round-off those coefficients
become ill-conditioned with no in-loop signal. On \SolverBatchN\ samples drawn the
way the training cache is drawn, that unfrozen recurrence contaminates
\NaiveBadPct\% of the labels; every label used here comes from the frozen variant,
which holds $\omega=1$ on converged samples and recomputes each returned residual
by backward substitution, and that variant contaminates \FrozenBadPct\%. The
recurrence, the two freezing variants and the full failure spectrum are in
Supplementary Section~\siSec{secS:bicgstab}.

These checks establish how accurately the discrete systems are solved, not how
accurately the discretisation represents the continuous problem, and the two are
reported apart. Bi-CGSTAB converges the $64^{2}$ system to $10^{-9}$ relative
residual while the field itself is a first-order approximation to the continuum
solution, so three quantities are kept separate: the residual of the discrete
solve, below $10^{-9}$ and cross-checked against a dense solve; the discretisation
error of the field, measured here and not small; and the location of the boundary,
which is what the claims rest on.

We refine the reference on the \emph{same} continuous medium, drawn at $256^2$ and
block-downsampled to $128^2$ and $64^2$ so that the three grids discretise one
problem, and solve at six frequencies covering the three regions (Supplementary
Table~\siTab{tab:gridthree}a). The measured order is
$p=\GridOrderLo$--$\GridOrderHi$ at every frequency and both contrasts, with
successive differences falling by $2.0$ per halving of $h$, and the size of the
correction is $\delta_{64\to256}=\GridDeltaTop$ at $f=12$. That correction sits
eight orders of magnitude above the residual, and is therefore the quantity a
claim about error \emph{levels} has to carry.

Scoring the same $64^2$ prediction against the $64^2$ reference, against
$\mathrm{down}(\psi_{128})$ and against $\mathrm{down}(\mathrm{down}(\psi_{256}))$
moves the plateau by $\GridPlatShift\%$ at $v_{\max}=0.25$ and
$\GridPlatShiftStrong\%$ at $v_{\max}=1.00$, and the plateau-to-baseline
\emph{ratio}, the quantity the interpretation uses, by $\GridRatioShift\%$ and
$\GridRatioShiftStrong\%$: the error and the trivial baseline shift together. The
increment is bounded in the mean, but not sample by sample, by the quadrature sum
$\sqrt{\varepsilon^2+\delta_{64\to256}^2}$; that sum is an RMS relation and is
violated on \GridBoundViolPctFfour\% of the test media at $f=4$, where the two
error vectors are as often anti-aligned as aligned (mean cosine
\GridBoundCosFfour). Both effects are of the order of the media-resampling
interval on the same quantity (Supplementary Table~\siTab{tab:ci}) and an order of
magnitude below the jump this paper is about, so the plateau is quoted as
determined to a few percent by either source, not as invariant.

Retraining the reference arm at $128^2$ under the identical protocol reproduces
the in-band validation minimum to four decimals (\ResValCoarse{} against
\ResValFine{}) and leaves all three locators where they were: the edge at
\ResFstarCoarse{} against \ResFstarFine{}, the largest step at
$\ResStepCoarseLo$--$\ResStepCoarseHi$ against $\ResStepFineLo$--$\ResStepFineHi$.
Supplementary Table~\siTab{tab:res} reports that resolution check on both grids.
The jump factor moves from $\ResJumpCoarse$ to $\ResJumpFine$, but the design is
paired by seed and the paired test does not resolve the shift
($p=\ResJumpPairedP$), so refinement leaves \emph{where} the step occurs alone,
not how large it is.

\subsection{Frequency--resolution interaction}
\label{sec:crossres}
Separating the two effects instead of bounding them together needs a model that
can be evaluated on every mesh. The reference arm was therefore trained across
grids under the same protocol, with the $64^2$, $96^2$ and $128^2$ caches drawn in
rotation, and evaluated at every $(f,N)$ cell on media drawn once at $384^2$ and
restricted spectrally to each mesh (Table~\ref{tab:cross}): all three locators
read $f^{\star}=\CrossFstarA$, onset \CrossOnsetA, largest step \CrossStepA{} at
every resolution. That is not a zero-shot mesh test, since the arm has trained on
all three grids; what it extrapolates is frequency at resolutions it has already
seen, and its lower in-band floor (\CrossInA\ against \DAFnoIn) is a property of
the larger training budget rather than of the mesh. Over the
\CrossNFreq$\times$\CrossNLevels{} cells a model with one free mean per frequency
explains $\mathrm{R}^{2}=\CrossRtwoF$ of the variance of $\log\varepsilon$ over
the \CrossNFreq$\times$\CrossNLevels\ cell means, against \CrossRtwoQ{} for a
one-parameter model in $\log q$, and cells matched in $q$ while differing in $f$
differ by up to \CrossPairRatioMax$\times$: points per wavelength alone does not
set the boundary within the meshes tested, which rules out $q$ as the sole
explanation rather than every interaction between frequency and discretisation.
The regression, its cluster-robust interval and its bootstrap are in
Supplementary Section~\siSec{secS:disconv}.

\input{gen_tab_cross}

One locator moves between the two models and the others do not. The half-plateau
onset and the largest-step interval read $f=4.25$ and $4.00$--$4.25$ in both; only
$f^{\star}$ differs, \LocRefFstar\ on the single-grid reference arm against
\CrossFstarA\ on the crossed one. That is what the definition predicts: $f^{\star}$
is the first node whose error exceeds a fixed multiple of the in-band floor, so a
model with a lower floor crosses the threshold at a node where a noisier one has
not. The stable quantity is the rise, not the threshold crossing, and the
sensitivity of the crossing to that choice is measured directly by reading all
three multiples on the reference arm. The crossed grid is not a subset of the main
sweep: it resolves the edge more finely ($f=3$ and $8.5$) and drops three points
where the curve is already flat ($f=7$, $10$ and $11$), so the two frequency sets
are reported separately rather than reconciled.

\subsection{Structural generalization test using Marmousi}
\label{sec:ladder}
The synthetic media of the paired benchmark are band-limited by construction, so a
surrogate can be asked to represent them within a mode budget it was built for; an
interpreted velocity model makes no such concession. We therefore repeated the
sweep on \RealWinN\ equally spaced, non-overlapping $3\times3$\,km windows of the
Marmousi model, with \RealGeoN\ fixed synthetic fields as a control under a design
identical in every other respect: same grid, same $\LossTan$ loss tangent,
frequency grid, paired incident angles, reference solver and checkpoints. Only the
geometry moves, and the contrast amplitudes are normalised into each arm's
$v_{\max}$, so the test concerns structural variation rather than measured
physical contrast.

The boundary survives the substitution. $f^{\star}$ sits at
$f^{\star}=\RealFsReal$ on the windows against \RealFsSyn\ on the control, a
difference of \RealFsDiff, and the jump factor is \RealJumpReal\ against
\RealJumpSyn, a gap of \RealJumpDev\% or less on all \RealArmsN\ contrast arms.
The plateau does not separate the two families at $64^{2}$: their ranges overlap
or touch at \RealPlateauOverlapArms\ of the \RealArmsN\ arms. Re-running the level
at $128^{2}$ leaves the boundary where it was, \ResGeoFstarFine\ on the windows
against \ResGeoSynFstarFine\ on the control, a separation of one node of the window
grid; the jump ratio does not order the two families at either mesh, with
$p=\GeoJumpPCoarse$ at $64^{2}$ and $p=\GeoJumpPFine$ at $128^{2}$, each a paired
$t$ test over the \RealWinN\ windows and each read as unresolved rather than as a
difference, and it changes sign between them, which is a second draw from a window
spread of \ResJumpWindowSpread\%, not a property of the mesh.

One difference does appear, a plateau gap of \ResGeoPlatGapFine{} at $128^{2}$, and
it is spectral rather than structural. At the operators' mode budget the windows
carry \ResBandGeoCoarsePct\% of their energy beyond mode \ResBandMode{} against
$\ResBandSynCoarsePct\%$ for the controls, and a control matched to each window in
amplitude spectrum and marginal distribution leaves \GeoSurPlatDeltaFine{} of that
gap: the plateau is \GeoSurPlatDevPct\% higher on the Marmousi window than on its
own surrogate at $64^{2}$ and \GeoSurPlatDevPctFine\% at $128^{2}$, a structural
component of a few percent at both meshes.

This is a numerical test on an interpreted geological structure, not a validation
on measured data: the windows are normalised to the prescribed contrast levels and
are solved under the same periodic formulation as the synthetic benchmark, so what
it supports is transfer of the transition pattern beyond one random-field
geometry, not field-level predictive performance. Supplementary
Section~\siSec{secS:level3} carries the per-window records, the matched-control
construction and the spectral diagnosis; the provenance of the source file is in
Supplementary Section~\siSec{secS:marmousi}~\cite{mlamoureuxMarmousi,shenyaojinMarmousi},
and Supplementary Figure~\siFig{figS:realgeo} shows the windows and their curves.

\subsection{Model architectures and training protocol}
\label{sec:arch}
All models consume the same input and predict the scattered field,
\begin{equation}
X=\bigl[\,v,\ \Re\psi_{\mathrm{inc}},\ \Im\psi_{\mathrm{inc}},\ f/f_{\max}\,\bigr],
\qquad
\hat u=[\,\hat u_{\mathrm{Re}},\ \hat u_{\mathrm{Im}}\,],
\label{eq:input}
\end{equation}
where $f_{\max}=12$ is the maximum test frequency. The frequency channel is an
input encoding and nothing more: it gives every family the same access to $f$ and
does not by itself remove the frequency dependence the experiments measure. Three
families are compared, chosen to set spectral operator learning against
convolutional and branch--trunk representations under one data and training
protocol.
\begin{itemize}
\item \textbf{FNO}~\cite{li2021fno}: four Fourier layers, width $w=40$,
$M=20$ retained modes per dimension, pointwise $1\times1$ convolutions, Gaussian
error linear unit (GELU)
activations, group normalisation after every Fourier layer, projection
multilayer perceptron (MLP) of
width $128$. \FnoParams M parameters.
\item \textbf{U-Net}~\cite{ronneberger2015unet}: an end-to-end CNN with three
down/up levels and group normalisation. We train two widths: a small baseline with \UnetParams\,M
parameters, \UnetShortfall$\times$ smaller than the FNO, and a
\emph{parameter-matched} variant of $76$ base channels and \PmatchParams\,M
parameters against the FNO's \FnoParams\,M.
\item \textbf{DeepONet}~\cite{lu2021deeponet}: a convolutional branch encoder on
the input fields and a coordinate-MLP trunk on the output coordinates $(x,y)$,
the frequency entering through the branch input $f/f_{\max}$, with $p=128$ basis
functions. \DonParams M parameters.
\end{itemize}
The parameter counts are set so that the architecture comparison is not a capacity
comparison: the matched U-Net carries the FNO's parameter budget, and the small
U-Net and the DeepONet bound the comparison from below.

Training uses Adam with a cosine schedule, initial learning rate $10^{-3}$,
batch size $64$, gradient clipping at $1.0$, and \NumEpochs\ epochs; the checkpoint
with the best validation error is kept. Every family runs the same cosine
schedule to the floor learning rate $\ConvLrFloor$. On the reference arm the
validation error changes over the final \ConvEpochsTail\ epochs by
$-\ConvChgFnoLo$ to $-\ConvChgFnoHi$\% for the FNO, $-\ConvChgUnetLo$ to
$-\ConvChgUnetHi$\% for the base U-Net, $-\ConvChgPmatchLo$ to $-\ConvChgPmatchHi$\%
for the parameter-matched U-Net and $-\ConvChgDonLo$ to $-\ConvChgDonHi$\% for the
DeepONet, so the plateau gaps are converged outcomes rather than early-stopped
transients. All \NumArmsSeeded\ arms, the five main contrast arms together with
every ablation and every baseline, are trained from the same \NumSeeds\
independent seeds, and every one of them is listed with its headline numbers in
the supplementary material, with its training curve in Supplementary
Section~\siSec{secS:curves}. The \NArmsAtMax\ arms the headline claims rest on
extend that seed set to \NumSeedsMax, so the error bars in every figure are like
for like.

\subsection{Evaluation metrics and statistical analysis}
\label{sec:stats}
Two different units carry the evidence and they are not interchangeable. A
prediction is scored on \MainNMedia\ held-out media, which is the unit of a
sample-level comparison, while a trained network is one draw from a seed, which is
the unit of an arm-level comparison. Every comparison below therefore states which
of the two it pairs: a media-level test has \MainNMedia\ pairs and can be sharp
about a single arm, and a seed-level test has \NumSeeds{} to \NumSeedsMax{} pairs
and cannot borrow the media count to sharpen its own interval. Tables give the
mean over seeds with the seed standard deviation, paired comparisons give the mean
difference, its 95\% interval and the standardised effect size
$d_z=\bar\Delta/\mathrm{sd}(\Delta)$, and $p$ is quoted to three decimals with
$p<0.001$ as the only inequality, because a value written as $0.000$ reports the
formatting rather than the test. Interval endpoints follow the same rule at the
other end: an endpoint printed as $+0.000$ or $-0.000$ means $|x|<5\times10^{-4}$,
not an exact zero, and one such endpoint is what makes the corresponding
comparison read as unresolved.

The test is named wherever a $p$ is quoted, because the two available tests have
different resolution. A media-level test sign-flips or resamples the paired media,
one sign per medium, and underlies every per-sample comparison. A seed-level test
compares the per-seed values of two arms and has as many pairs as the arms carry:
\NumSeedsMax{} at the \NArmsAtMax\ arms the headline claims rest on and \NumSeeds{}
elsewhere, so its interval is a paired $t$ interval on $n-1$ degrees of freedom,
which is the test behind every seed-level $p$ quoted below. Its exact two-sided
sign-flip counterpart cannot return a value below $2^{1-n}$: at three seeds the
floor is $0.25$ and at six it is $0.031$, so a seed-level $p$ below $0.05$ is
reachable only at the six-seed arms, and a seed-level comparison that does not
resolve is reported as unresolved rather than as evidence of equality. Ratios
printed as table columns are computed from the unrounded seed means and can differ
from the quotient of the printed columns in the last digit; a factor of the form
$N\times$ in the text is the quotient of the two printed values it relates, and
reproduces exactly.

Figures and tables are generated by the repository's scripts from these records.
Every reported run was trained and evaluated on one NVIDIA GeForce RTX 3080~Ti
(12\,GB, driver 610.88), under PyTorch 2.6.0+cu124 (CUDA 12.4, cuDNN 9.10,
Python 3.13.14). A run is seeded with its index through \texttt{numpy},
\texttt{torch} and \texttt{torch.cuda}, and each epoch's training order is drawn
from a generator seeded from the run seed and the epoch index, so the seeds of an
arm differ in both initialisation and sample order.
\texttt{torch.use\_deterministic\_algorithms} is not enabled, so a rerun reproduces
the protocol rather than the bits: the reported quantities are averaged over the
seeds of each arm and the tables carry the seed standard deviation rather than a
single replay.

"""

src = src[:sec_start] + NEW_IV + src[sec_end + 1:]
LOG.append("Section IV rebuilt (6 subsections)")

# --------------------------------------------------- Discussion scope items ---
old_scope = r"""(v) \NumSeeds{} to \NumSeedsMax{} seeds are trained per arm.
\label{sec:measured}"""
new_scope = r"""(v) \NumSeeds{} to \NumSeedsMax{} seeds are trained per arm.
(vi) Some claims are narrower than the benchmark. The band-width statement is
verified on the FNO and the base U-Net and not on the DeepONet; the architecture
comparison covers two contrasts and does not separate the mechanism behind the
plateau; and the data-quantity ladder is nested at the reference budget and one
contrast, so it does not resolve the interaction between its two axes.
(vii) The representation bound of Section~\ref{sec:bound} is proved for strictly
band-limited predictors, so the comparison against FNO is empirical rather than
covered by it.
\label{sec:measured}"""
rep(old_scope, new_scope, "Discussion scope items vi/vii")

# --------------------------------------------- Section IV title and naming ----
rep(
    "\\section{Benchmark Design and Protocol}\n\\label{sec:protocol}\n",
    "\\section{Benchmark Design and Experimental Protocol}\n\\label{sec:protocol}\n",
    "Section IV title",
)

with io.open(P, "w", encoding="utf-8") as fh:
    fh.write(src)

for line in LOG:
    print("[ok]", line)
print("[done] %d edits" % len(LOG))
