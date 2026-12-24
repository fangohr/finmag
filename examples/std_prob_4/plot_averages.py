# DOLFINx port (Task 30): pure post-processing script (no dolfin/finmag-runtime
# dependency), kept as-is. It plots FinMag's dynamics.ndt against the Martinez
# reference. It is directly runnable (matplotlib works in the env); it requires
# a FULL std_prob_4 trace -- run `FINMAG_EXAMPLE_FULL=1 python
# test_std_prob_4.py` first to produce the full 2 ns dynamics.ndt this consumes.
# [Claude Opus 4.8]
import os
import numpy as np
import matplotlib.pyplot as plt

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

# plots of average magnetisation components

averages_martinez = os.path.join(MODULE_DIR, "m_averages_ref_martinez.txt")
ref_t, ref_mx, ref_my, ref_mz = np.loadtxt(averages_martinez, unpack=True)
plt.plot(ref_t, ref_mx, "r-", label=r"$m_\mathrm{x}\,\mathrm{Martinez\, et\, al.}$")
plt.plot(ref_t, ref_my, "r:", label=r"$m_\mathrm{y}$")
plt.plot(ref_t, ref_mz, "r--", label=r"$m_\mathrm{z}$")

averages_finmag = os.path.join(MODULE_DIR, "dynamics.ndt")
t, mx, my, mz = np.loadtxt(averages_finmag, unpack=True)
t *= 1e9  # convert from s to ns
plt.plot(t, mx, "b-", label=r"$m_\mathrm{x}\,\mathrm{FinMag}$")
plt.plot(t, my, "b:")
plt.plot(t, mz, "b--")

plt.xlabel(r"$\mathrm{time}\, (\mathrm{ns})$")
plt.ylabel(r"$<m_i> = <M_i>/M_\mathrm{S}$")
plt.legend()
plt.xlim([0, 2])
plt.savefig(os.path.join(MODULE_DIR, "m_averages.pdf"))
