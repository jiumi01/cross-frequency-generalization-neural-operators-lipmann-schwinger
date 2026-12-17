# -*- coding: utf-8 -*-
"""Falsifiability probe for check_pdf_refs.

The gate must fire on the exact defect that reached the delivered PDF (a
paragraph-anchored label rendering as V-C0a) and stay silent on clean rendered
text.  A gate that only ever says OK is worse than no gate, so both directions
are exercised here, on synthetic text and on the actual PDFs.
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_pdf_refs as G


def main():
    clean = ("Section V-C describes the probes. The reference returns 4.50 and "
             "Table 11 lists the budgets; no placeholder remains.")
    bad_ref = "The diagnostics of Section V-C0a quantify that gap."
    bad_ref2 = "See Section III-A0a and Section VI-C0a for the two bounds."
    bad_qq = "The value is ?? in the table."

    b0, q0 = G.scan_text(clean)
    b1, q1 = G.scan_text(bad_ref)
    b2, q2 = G.scan_text(bad_ref2)
    b3, q3 = G.scan_text(bad_qq)

    ok = ((not b0 and not q0) and (len(b1) == 1) and (len(b2) == 2)
          and (not q0) and (len(q3) == 1))
    print("clean silent: %s | V-C0a caught: %s | III-A0a/VI-C0a caught: %s | "
          "'??' caught: %s" % ((not b0 and not q0), bool(b1), len(b2) == 2,
                               bool(q3)))

    # Also verify the gate is reading the delivered PDFs (must not be empty).
    live_ok = True
    for pdf in G.PDFS:
        if not os.path.exists(pdf):
            live_ok = False
            print("missing", pdf)
            continue
        txt = G.extract(pdf)
        bad, qq = G.scan_text(txt)
        print("%s: %d chars, malformed=%d, '??'=%d"
              % (os.path.basename(pdf), len(txt), len(bad), len(qq)))
        live_ok = live_ok and len(txt) >= G.MIN_CHARS and not bad and not qq
    ok = ok and live_ok
    print("PDF REF GATE PROBE: %s" % ("passed" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
