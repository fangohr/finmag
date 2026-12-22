"""A first finmag simulation: the small barmini example.

After ``pixi run -e dolfinx setup`` has run once, run it with

    pixi run -e dolfinx demo

or ``pixi run -e dolfinx python examples/quickstart/barmini.py``.

barmini is a 3 nm x 3 nm x 10 nm permalloy bar, magnetised along (1, 0, 1)
at the start. The script integrates the Landau-Lifshitz-Gilbert equation for
0.1 ns and then relaxes the bar to equilibrium. It takes about a minute and
writes no files.
"""
import time

import finmag

sim = finmag.example.barmini()

t0 = time.time()
sim.run_until(1e-10)  # simulated time in seconds
print(f"t = {sim.t:.3g} s, m_average = {sim.m_average}, "
      f"total energy = {sim.total_energy():.4g} J  ({time.time() - t0:.0f} s)")

t0 = time.time()
sim.relax()  # integrate until the magnetisation stops changing
print(f"relaxed at t = {sim.t:.3g} s, m_average = {sim.m_average}  "
      f"({time.time() - t0:.0f} s)")
