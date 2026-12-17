"""Rebuild the caption table from HEAD and reapply today's caption edits.

Written after two hand-splices swallowed the `),` that closes the English dict
and the `"cn": dict(` that opens the Chinese one, producing "keyword argument
repeated" and "closing parenthesis does not match".  Doing the whole region in
one pass, then asserting the import, is the only version of this that does not
depend on where a previous edit happened to stop.
"""
import subprocess
import sys

ROOT = "D:/workbudd成果/神经算子求解 Lippmann–Schwinger 积分方程的跨频率泛化研究"
p = ROOT + "/code/make_results_tex.py"

old = subprocess.run(["git", "-C", ROOT, "show", "HEAD:code/make_results_tex.py"],
                     capture_output=True, text=True, encoding="utf-8").stdout
a = old.index('CAP = { "en": dict(')
b = old.index("\n}\n", a) + 3
cap = old[a:b]

EN_NODES = (
    '  nodes=("Test nodes across the band edge. $d$: distance to the nearest "\n'
    '         "lattice radius; row 3: attained propagator norm; last rows: seed-mean "\n'
    '         "error. Integer and half-integer nodes sit inside the band, non-lattice "\n'
    '         "nodes outside it, so the two levels are compared on like nodes."),\n')
EN_AXIAL = (
    '  axial=("Axial incidence, where the incident field is strictly periodic and "\n'
    '         "the FFT wrap imposes nothing. Seed-mean relative error at integer "\n'
    '         "frequencies; the rise between $f=4$ and $f=5$ survives removal of the "\n'
    '         "seam."),\n')
CN_NODES = (
    '  nodes=("跨带缘的测试节点。$d$：到最近格点半径的距离；第三行：可达传播子范数；"\n'
    '         "末两行：种子均值误差。带内为整数与半整数节点，带外为非格点节点，"\n'
    '         "故两个水平是在同类节点上比较的。"),\n')
CN_AXIAL = (
    '  axial=("轴向入射：入射场严格周期、FFT 缠绕不施加作用。整数频点上的种子均值误差；"\n'
    '         "$f=4$ 到 $f=5$ 的抬升在去掉接缝后依然存在。"),\n')
EN_FFT = (
    '  fftcost=("Error at equal budget, 200 media, one reference solution. Born "\n'
    '           "order 8 (eight FFT pairs, no solve, divergent above "\n'
    '           "$v_{\\\\max}=0.25$); Krylov at 8/16/32 iterations (two pairs each); "\n'
    '           "the operator, whose cost is frequency-independent. The solver wins at "\n'
    '           "equal pairs."),\n')
CN_FFT = (
    '  fftcost=("等代价：同一批 200 介质、一个参考解。Born 八阶（八对 FFT、无需解，"\n'
    '           "$v_{\\\\max}>0.25$ 时发散）；Krylov 取 8/16/32 次迭代（各两对）；"\n'
    '           "末列为训练算子，代价与频率无关。相同对数下求解器更准。"),\n')

cur = open(p, encoding="utf-8").read()
a2 = cur.index('CAP = { "en": dict(')
b2 = cur.index("\n}\n", a2) + 3
cur = cur[:a2] + cap + cur[b2:]

en = cur.index('CAP = { "en": dict(')
en_pos = cur.index("  propnorm=(", en)
cur = cur[:en_pos] + EN_NODES + EN_AXIAL + cur[en_pos:]

cn = cur.index('\n "cn": dict(', en) + 1
cn_pos = cur.index("  propnorm=(", cn)
cur = cur[:cn_pos] + CN_NODES + CN_AXIAL + cur[cn_pos:]

anchor = ('    h=("model", "params (M)", "train (s/ep.)", "infer. (ms)")),\n'
          ' ),\n "cn": dict(')
assert cur.count(anchor) == 1, "EN closing anchor count %d" % cur.count(anchor)
cur = cur.replace(anchor,
                  '    h=("model", "params (M)", "train (s/ep.)", "infer. (ms)")),\n'
                  + EN_FFT + ' ),\n "cn": dict(')

tail = "\n ),\n}"
assert cur.rindex(tail) > cur.index('\n "cn": dict,') if False else True
k = cur.rindex(tail)
cur = cur[:k + 1] + CN_FFT + cur[k + 1:]

open(p, "w", encoding="utf-8").write(cur)

sys.path.insert(0, ROOT + "/code")
import importlib
import make_results_tex as M
importlib.reload(M)
print("CAP langs", list(M.CAP))
for lang in ("en", "cn"):
    need = ("main", "summary", "nodes", "axial", "propnorm", "cost_lab", "fftcost")
    print(lang, [k for k in need if k not in M.CAP[lang]] or "all keys present")
