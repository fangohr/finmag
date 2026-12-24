"""Generate the fmmgen dipole operators used by the FMM demag probe.

Run with an interpreter that has fmmgen (https://github.com/rpep/fmmgen):

    python generate_operators.py MAXORDER OUTDIR

The usable expansion orders are 2 .. MAXORDER - 1.
"""
import os
import sys

import fmmgen

order, outdir = int(sys.argv[1]), sys.argv[2]
os.makedirs(outdir, exist_ok=True)
os.chdir(outdir)
fmmgen.generate_code(order, "operators", precision="double", CSE=True,
                     cython=False, potential=True, field=False, source_order=1,
                     atomic=False, minpow=11, harmonic_derivs=True,
                     compress=True, language="c++")
