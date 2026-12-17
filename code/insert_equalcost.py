import io
P = r'D:\workbudd成果\神经算子求解 Lippmann–Schwinger 积分方程的跨频率泛化研究\paper\en\main.tex'
t = io.open(P, encoding='utf-8').read()
anchor = '\\subsection{Cost at equal accuracy}\n\\label{sec:fftcost}'
assert t.count(anchor) == 1, t.count(anchor)

block = anchor + r'''

The numerical baselines are compared on one axis, error against applications of the
propagator, with no training data on either side. The truncated Krylov solve is read
at the iteration count, two propagator applications each, and the Born series at its
depth. Table~\ref{tab:equalcost} gives the result at the two contrasts and the two
end frequencies of the sweep.

\begin{table}[t]
\centering
\caption{Error at equal cost, 64$^2$, $\vartheta=0.5$, $\gamma=0.05$. Cost is counted in propagator applications; one Bi-CGSTAB iteration costs two and one Born order costs one. The reference is the same discrete solve converged to $10^{-13}$.}
\label{tab:equalcost}
\footnotesize
\begin{tabular}{@{}lcccc@{}}
\hline
 & \multicolumn{2}{c}{$v_{\max}=0.25$} & \multicolumn{2}{c}{$v_{\max}=1.00$}\\
cost & $f=4$ & $f=12$ & $f=4$ & $f=12$\\
\hline
Krylov, 16 & $6.1\times10^{-9}$ & $4.9\times10^{-7}$ & $7.2\times10^{-2}$ & $2.2\times10^{-1}$\\
Krylov, 32 & $2.8\times10^{-14}$ & $5.4\times10^{-13}$ & $4.7\times10^{-3}$ & $2.7\times10^{-2}$\\
Krylov, 64 & $2.8\times10^{-14}$ & $4.6\times10^{-14}$ & $1.2\times10^{-5}$ & $1.7\times10^{-3}$\\
Krylov, 128 & $2.8\times10^{-14}$ & $4.6\times10^{-14}$ & $8.1\times10^{-12}$ & $1.1\times10^{-7}$\\
Born, 2 & $4.2\times10^{-1}$ & $1.9$ & $9.3$ & $4.5\times10^{1}$\\
Born, 4 & $6.0\times10^{-1}$ & $3.4$ & $1.9\times10^{2}$ & $1.4\times10^{3}$\\
\hline
\end{tabular}
\end{table}

Two things follow. The truncated Krylov solve is a strong equal-cost baseline: at
$v_{\max}=1.00$ it reaches $1.2\times10^{-5}$ at 64 applications and $8.1\times10^{-12}$
at 128, so an error below $10^{-5}$ is available without a learned component. The
plain Born series is not: at this loss tangent its Neumann radius exceeds one at both
contrasts, the error grows with depth from the second order on, and no truncation of
it is competitive. The correction of Section~\ref{sec:borncorr} is therefore a
fitted two-term basis, and its advantage has to be read against the Krylov curve and
not against the series it is named after.'''
t = t.replace(anchor, block)
io.open(P, 'w', encoding='utf-8').write(t)
print('inserted', len(block))
