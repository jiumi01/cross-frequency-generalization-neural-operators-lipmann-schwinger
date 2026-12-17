# -*- coding: utf-8 -*-
"""Final pre-submission surgery on submission/IEEE-ACCESS/main.tex.

Every entry is (label, old, new).  The old string is matched with all
whitespace collapsed to \\s+, so a rewrite may sit across line breaks in the
source.  Each replacement must fire exactly once; a miss aborts the run so a
silent no-op cannot pass as a fix.
"""
import re
import sys
import pathlib

SRC = pathlib.Path(__file__).resolve().parents[1] / "submission" / "IEEE-ACCESS" / "main.tex"

EDITS = [
    # ---------------- hard errors ----------------
    ("H1 no locator fires",
     r"at $M\le4$ the truncation lifts the in-band floor until no locator fires, so the boundary is no longer identifiable.",
     r"at $M\le4$ the truncation lifts the in-band floor until the $f^{\star}$ rule declines to return a value; the onset and the largest step still read $4.25$ and $4.00$--$4.25$, so the boundary's position is no longer identifiable from $f^{\star}$."),

    ("H2 smallest mode budget",
     r"the half-plateau onset at the smallest mode budget reads the band-edge node $\LocModeOnsetLo$ rather than $\LocModeOnsetHi$",
     r"the half-plateau onset at $M=2$ reads the band-edge node $\LocModeOnsetLo$ rather than $\LocModeOnsetHi$"),

    ("H3 identical Fstar",
     r"a separation of one node of the window grid",
     r"identical at the precision the locator prints"),

    ("H4 data moves plateau: split the sentence",
     r"Within the tested ranges, capacity, data and mode budget move only the in-band floor. \CapFactor-fold more parameters leave the floor within \CapInBandDelta\% of the reference, an \NDataSizeFactor-fold larger training set moves the plateau by \NDataPlatSpread\% (Supplementary Section~\siSec{secS:dataladder}), and every retained-mode budget from $8$ to $32$ returns the same crossing",
     r"Within the tested ranges, capacity and mode budget move only the in-band floor. \CapFactor-fold more parameters leave the floor within \CapInBandDelta\% of the reference, and every retained-mode budget from $8$ to $32$ returns the same crossing"),

    ("H4b data sentence after ladder",
     r"stays there, which leaves the locator unchanged above $M=4$.",
     r"stays there, which leaves the locator unchanged above $M=4$. Data behaves differently: an \NDataSizeFactor-fold larger training set lowers the in-band floor and moves the plateau by \NDataPlatSpread\%, a shift that leaves the boundary where it is (Supplementary Section~\siSec{secS:dataladder})."),

    # ---------------- undefined "factorization" ----------------
    ("H5a factorization 1",
     r"two objects fail in mirror image, as the factorization predicts.",
     r"two objects fail in mirror image, as a split into a frequency-dependent Born term and a contrast-dependent residual predicts."),
    ("H5b factorization 2",
     r"which is the signature the factorization predicts for the contrast-controlled part of the operator.",
     r"which is the signature that split predicts for the contrast-controlled part of the operator."),
    ("H5c factorization 3",
     r"The factorization asserts that the dominant frequency-dependent component is representable analytically while contrast-dependent multiple scattering remains the residual.",
     r"That split makes the dominant frequency-dependent component representable analytically and leaves contrast-dependent multiple scattering as the residual."),

    # ---------------- "stated criteria" / "pre-specified" ----------------
    ("H6a criteria stated",
     r"Two depths were run at $v_{\max}=0.25$ and scored against stated criteria.",
     r"Two depths were run at $v_{\max}=0.25$ and scored against two criteria: the in-band error must be lower than both the trained operator's and the head's, and the plateau must be at least $2\times$ below the trained operator's."),
    ("H6b threshold reference",
     r"against a stated threshold of two.",
     r"against the $2\times$ threshold set above."),
    ("H6c pre-specified",
     r"and the exact test is the pre-specified one.",
     r"and the exact test is the one used for every paired comparison in this paper."),

    # ---------------- abstract: band-limited claim ----------------
    ("H7 abstract scope",
     r"The procedure holds for band-limited operators on a fixed grid, and the benchmark and the depth-selection procedure are publicly available.",
     r"The procedure requires a fixed grid and in-band reference solutions, and both the benchmark and the depth-selection procedure are publicly available."),

    # ---------------- minor ----------------
    ("M1 abstract arm qualifier",
     r"raises its relative error by a factor of \CliffLo--\CliffHi\ within the first unit beyond the band edge",
     r"raises its relative error by a factor of \CliffLo--\CliffHi\ on all five contrast arms within the first unit beyond the band edge"),

    ("M2 HNO trunk wording",
     r"The FFT branch is replaced with a hybrid SIREN and learnable-Fourier trunk, together with a dual-path branch that applies bounded multiplicative gating to its per-mode coefficients.",
     r"The FFT branch is replaced by a trunk built from SIREN layers and a learnable Fourier basis, and a dual-path branch applies bounded multiplicative gating to its per-mode coefficients."),

    ("M3 validation change direction",
     r"changes by $-\ConvChgFnoLo$ to $-\ConvChgFnoHi$\% for the FNO, $-\ConvChgUnetLo$ to $-\ConvChgUnetHi$\% for the base U-Net, $-\ConvChgPmatchLo$ to $-\ConvChgPmatchHi$\% for the parameter-matched U-Net, and $-\ConvChgDonLo$ to $-\ConvChgDonHi$\% for the DeepONet.",
     r"falls by \ConvChgFnoLo--\ConvChgFnoHi\% for the FNO, \ConvChgUnetLo--\ConvChgUnetHi\% for the base U-Net, \ConvChgPmatchLo--\ConvChgPmatchHi\% for the parameter-matched U-Net, and \ConvChgDonLo--\ConvChgDonHi\% for the DeepONet."),

    ("M5 onset missing from list",
     r"leaves all three locators where they were: the edge at \ResFstarCoarse{} against \ResFstarFine{}, the largest step at",
     r"leaves all three locators where they were: the edge at \ResFstarCoarse{} against \ResFstarFine{}, the onset at \ResOnsetCoarse{} against \ResOnsetFine{}, the largest step at"),

    ("M6 word order",
     r"so refinement leaves where the step occurs alone, not how large it is.",
     r"so refinement leaves the location of the step unchanged, not its size."),

    ("M7 methods singular",
     r"remain the standard method for the forward problem",
     r"remain the standard approach for the forward problem"),

    ("M8 column count",
     r"Each column records one item: the training frequencies used, whether the comparison is paired, whether a single grid is fixed, the variables swept, whether a band edge and a plateau are both reported, and whether labels exist at the target frequency.",
     r"Each column records one item: the training frequencies used, whether the comparison is paired, whether a single grid is fixed, the variables swept, whether a band edge and a plateau are both reported, whether labels exist at the target frequency, and the remedy the work adopts."),

    ("M9a eq symbol punctuation",
     r"\qquad \boldsymbol{\xi}\in 2\pi\Z^{2},",
     r"\qquad \boldsymbol{\xi}\in 2\pi\Z^{2}."),
    ("M9b eq system punctuation",
     r"A(v,f) = I - \kappa^{2}\,\Gk V,",
     r"A(v,f) = I - \kappa^{2}\,\Gk V."),
    ("M9c eq gnorm punctuation",
     r"\qquad 0<\gamma<1,",
     r"\qquad 0<\gamma<1."),
    ("M9d eq discrete punctuation",
     r"\mathcal{F}[v\boldsymbol{\psi}]\bigr],",
     r"\mathcal{F}[v\boldsymbol{\psi}]\bigr]."),

    ("M10 first block",
     r"The first block is the primary result: on the strictly delimited periodic Lippmann--Schwinger benchmark the relative $L_2$ error curve rises slowly in band, steps at the training edge, and plateaus at the trivial baseline.",
     r"The primary result is the error curve itself: on the strictly delimited periodic Lippmann--Schwinger benchmark the relative $L_2$ error rises slowly in band, steps at the training edge, and plateaus at the trivial baseline."),

    # ---------------- AI tell: "N + noun, and each ..." ----------------
    ("A1 three constructions",
     r"Three Born constructions appear in this paper, and each is scored on its own output.",
     r"Three Born constructions are scored on their own output."),
    ("A2 three features",
     r"Three features recur, and each is reported with the restriction under which it holds.",
     r"Three features recur, each under the restriction stated with it."),
    ("A3 two ratios",
     r"Two different ratios are quoted in this paper, and each carries a name.",
     r"Two ratios are quoted in this paper, distinguished by name."),
    ("A4 four changes",
     r"boundary has been re-measured under four independent changes, and each returns it.",
     r"boundary survives four independent changes."),

    # ---------------- AI tell: meta-discourse ----------------
    ("A5 drop anchor meta-sentence",
     r"Figure~\ref{fig:anchor} plots it. The anchor is scored on three properties.",
     r"Figure~\ref{fig:anchor} plots it."),

    # ---------------- AI tell: negative labels ----------------
    ("A6 plateau heading",
     r"\emph{(iii) A plateau, not a continued rise.}",
     r"\emph{(iii) A plateau from $f=6$ onward.}"),
    ("A7 rise heading",
     r"\subsubsection{The boundary is a rise, not a gradual decay}",
     r"\subsubsection{Shape of the rise across contrast}"),

    # ---------------- residual defensiveness ----------------
    ("D1 not invariant",
     r"so the plateau is determined to a few percent by either source; it is not invariant.",
     r"so the two sources fix the plateau to a few percent."),
    ("D2 duplicated bound disclaimer",
     r"A standard FNO is not strictly band-limited, because its pointwise nonlinearities regenerate components outside the retained modes, so the bound does not cover it.",
     r"A standard FNO regenerates components outside the retained modes, so the bound does not cover it; Section~\ref{sec:spectrum} quantifies that gap."),
    ("D3 scope aside in results",
     r"The scope is a periodic domain, one equation family, and contrasts up to $v_{\max}=1.00$.",
     r""),
    ("D4 not a spectral analysis",
     r"and the norm and depth diagnostics used here are not a spectral analysis of it.",
     r"the norm and depth diagnostics used here locate the boundary through operator norm and truncation rank."),
    ("D5 ensemble not a measurement",
     r"Ensemble agreement is not an out-of-band measurement, since the members err together.",
     r"The members err together, so ensemble agreement measures in-band consistency only."),

    # ---------------- submission packaging ----------------
    ("P4a Figure to Fig.",
     r"Figure~\ref{fig:main} shows the relative",
     r"Fig.~\ref{fig:main} shows the relative"),
    ("P5 keywords order",
     r"\begin{keywords} Fourier neural operator, cross-frequency generalization, Helmholtz scattering, Lippmann--Schwinger equation, neural operator benchmark, scientific machine learning \end{keywords}",
     r"\begin{keywords} Cross-frequency generalization, Fourier neural operator, Helmholtz scattering, Lippmann--Schwinger equation, neural operator benchmark, scientific machine learning \end{keywords}"),
]


def pat_of(old: str) -> str:
    words = old.split()
    return r"\s+".join(re.escape(w) for w in words)


def main() -> int:
    text = SRC.read_text(encoding="utf-8")
    original = text
    failures = []
    for label, old, new in EDITS:
        pat = pat_of(old)
        hits = len(re.findall(pat, text))
        if hits != 1:
            failures.append((label, hits))
            continue
        text = re.sub(pat, lambda m: new, text, count=1)
    if failures:
        print("ABORT: these edits did not fire exactly once:")
        for label, hits in failures:
            print("  %-42s hits=%d" % (label, hits))
        return 1
    SRC.write_text(text, encoding="utf-8")
    print("applied %d edits to %s" % (len(EDITS), SRC))
    print("bytes: %d -> %d" % (len(original.encode()), len(text.encode())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
