<img src="dev/logos/finmag_logo.png" width="300" align="right">

# FinMag: finite-element micromagnetic simulation tool
Marc-Antonio Bisotti<sup>1</sup>, Marijan Beg<sup>1,2</sup>, Weiwei Wang<sup>1</sup>, Maximilian Albert<sup>1</sup>, Dmitri Chernyshenko<sup>1</sup>, David Cortés-Ortuño<sup>1</sup>, Ryan A. Pepper<sup>1</sup>, Mark Vousden<sup>1</sup>, Rebecca Carey<sup>1</sup>, Hagen Fuchs<sup>3</sup>, Anders Johansen<sup>1</sup>, Gabriel Balaban<sup>1</sup>, Leoni Breth<sup>1</sup>, Thomas Kluyver<sup>1,2</sup>, Sam Holt<sup>4</sup>, and Hans Fangohr<sup>1,2,4</sup>

<sup>1</sup> *Faculty of Engineering and the Environment, University of Southampton, Southampton SO17 1BJ, United Kingdom*  
<sup>2</sup> *European XFEL GmbH, Holzkoppel 4, 22869 Schenefeld, Germany*  
<sup>3</sup> *Helmholtz-Zentrum Dresden-Rossendorf, Bautzner Landstraße 400, 01328 Dresden, Germany*  
<sup>4</sup> *Max Planck Institute for the Structure and Dynamics of Matter, Luruper Chaussee 149, 22761 Hamburg, Germany*  

| Description | Badge |
| --- | --- |
| Tests | [![test-fast](https://github.com/fangohr/finmag/workflows/test-fast/badge.svg)](https://github.com/fangohr/finmag/actions) |
|       | [![test-macos](https://github.com/fangohr/finmag/workflows/test-macos/badge.svg)](https://github.com/fangohr/finmag/actions) |
|       | [![docker-image](https://github.com/fangohr/finmag/workflows/docker-image/badge.svg)](https://github.com/fangohr/finmag/actions) |
| Binder | [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/fangohr/finmag/HEAD?filepath=binder%2Findex.ipynb) |
| License | [![License](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause) |
| DockerHub | [![DockerHub](https://img.shields.io/badge/DockerHub-finmag-blue.svg)](https://hub.docker.com/u/finmag/) |
| DOI | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.1216011.svg)](https://doi.org/10.5281/zenodo.1216011) |



## About the `main` branch (python3, dolfinx)

We are working towards a python3 version of finmag making use of the newer [dolfinx](https://github.com/FEniCS/dolfinx). That is now on `main`, and not necessarily usable (yet): it supports a documented subset of the original finmag (serial, deterministic micromagnetics; see [docs/SUPPORTED.md](docs/SUPPORTED.md)), and it is currently slower than the original (1.8 times in the one direct comparison, with the default demag solver; see [docs/performance.md](docs/performance.md)). Details of the port are in [dolfinx-transition.md](dolfinx-transition.md).

For production computation, use either the python3 version with dolfin 2019 or the python2 version (see the next two sections).

### Install, test and run a simulation (Linux and macOS)

The `main` branch runs on **Linux (x86-64)** and **macOS on Apple Silicon (arm64)**, and CI tests both. The commands are the same on both systems.

1. Install [pixi](https://pixi.sh), version 0.68 or newer (check with `pixi --version`; update with `pixi self-update`). On macOS, also install the Xcode Command Line Tools if you have not already (`xcode-select --install`): the native extensions are compiled with them.

2. Get the code, install the dependencies, and build finmag (the first run installs about 1.5 GB of packages into `.pixi/` and takes a few minutes):

       $ git clone https://github.com/fangohr/finmag.git
       $ cd finmag
       $ pixi run setup

3. Run a small simulation (a permalloy bar; takes about a minute):

       $ pixi run demo

   It runs [`examples/quickstart/barmini.py`](examples/quickstart/barmini.py). To run your own script, use `pixi run python my_script.py`, for example:

   ```python
   import finmag

   sim = finmag.example.barmini()   # 3x3x10 nm permalloy bar, m0 = (1, 0, 1)
   sim.run_until(1e-10)             # integrate the LLG equation for 0.1 ns
   print(sim.m_average)             # volume-averaged magnetisation
   print(sim.total_energy())        # total energy, J
   sim.relax()                      # relax to equilibrium
   ```

   For your own geometry and materials, use `finmag.sim_with(mesh, Ms, m_init, ...)` with a `dolfinx.mesh.Mesh`; [docs/SUPPORTED.md](docs/SUPPORTED.md) lists what is available, and [`examples/`](examples) has more scripts.

   For larger problems, choose a faster demag solver:

   | `sim_with(...)` | Use it for |
   |---|---|
   | `demag_solver='FMM', demag_solver_type='LU'` | thin films and other meshes with more than a few thousand boundary nodes |
   | `demag_solver_type='LU'` | smaller meshes |
   | neither (the default) | solid meshes above roughly 100,000 nodes, where `'LU'` needs a lot of memory; `demag_solver='FMM'` still helps |

   On a thin film with 8,316 boundary nodes, 0.5 ns take 453 s with the default, 393 s with `'LU'` and 84 s with `'FMM'` and `'LU'` (12-core Apple Silicon Mac; [more timings](docs/performance.md#demag-solvers-compared-2026-12-24)).

   `pbc='1d'` or `pbc='2d'` makes the simulation periodic along x, or x and y. This works differently inside than in the older versions, and the demagnetising field now has to be periodic too: read [docs/periodic-boundaries.md](docs/periodic-boundaries.md) before moving an old script over.

4. Run the tests (the same 32 test groups CI runs; about 15 minutes):

       $ pixi run test

   Every group should pass; the run stops at the first group that fails.

On `main`, everything runs on DOLFINx: the pixi workspace has a single environment, and it is the DOLFINx one, so plain `pixi run …` is all you need. (Parts of the original finmag that are not ported yet are still in the source tree, unchanged; they need the old dolfin and cannot run on `main`. [docs/SUPPORTED.md](docs/SUPPORTED.md) lists what is ported.) More detail, including troubleshooting the native build and macOS notes, is in [docs/INSTALL.md](docs/INSTALL.md); [docs/testing.md](docs/testing.md) describes all test lanes.

## About the python3 version with dolfin 2019 (pixi)

There is a working python3 version that still uses the *old* dolfin (FEniCS 2019.1.0) rather than dolfinx. It is tagged [`python3`](https://github.com/fangohr/finmag/releases/tag/python3) and came out of the pixi branch ([PR #50](https://github.com/fangohr/finmag/pull/50)). It is the python2 code moved to python3, with dolfin updated from 2017 to 2019: the same algorithms and interface, and the compiled native extensions (`llg`, `sundials`, `llb`) are still built and used. A broad python3 core test suite was recorded green (356 passed, 16 skipped, 6 xfailed); the porting record is preserved in [docs/archive/transition-notes.org](docs/archive/transition-notes.org).

It installs with [pixi](https://pixi.sh) and needs no container (Linux only, at present):

    $ git checkout python3
    $ pixi install
    $ pixi run barmini-smoke      # a small simulation
    $ pixi run barmini-suite      # the physics test suite (~30 min)

You do have to check out the tag: `main` has no FEniCS 2019 environment any more, and its `src/finmag` tree is the dolfinx port.

This version is not affected by the dolfinx port's known performance problem (see [docs/performance.md](docs/performance.md)): it keeps legacy's default field operator, which is assembled once and then applied, and its compiled right-hand side. It is therefore also the convenient baseline for comparing dolfinx-port performance against the pre-port code, without needing the python2 container.

That comparison has now been run (2026-10-09, recorded in [docs/performance.md](docs/performance.md)). On one magnetisation right-hand-side evaluation at 20787 dofs with demag, this dolfin-2019 lane takes 17.3 ms where the dolfinx port on `main` takes 30.5 ms — **1.8x** — down from 7.8x before the current round of performance fixes. Against the *same* assembly mechanism (`box-assemble`) the dolfinx port is already the faster of the two; the remaining gap is legacy's assemble-once-and-apply default, which the port has yet to rebuild.

## About the python2 version

- Finmag was intended to be a thin (and mostly) Python layer on top of [FEniCS](https://fenicsproject.org/) to enable Python-scripted multi-physics micromagnetic simulations. Accordingly, the name FINmag originates from the dolFIN interface to FEniCS. Some compiled code moved into the project.

- The code has been developed 2011-2017 by [Hans Fangohr](https://fangohr.github.io)'s group at the University of Southampton (UK), the European XFEL GmbH (Germany) and the Max Planck Institute for the
  Structure and Dynamics. Former group members have since moved to other places, and continued to contribute.
  
- This version of the code is tagged [`python2`](https://github.com/fangohr/finmag/releases/tag/python2). 

- The GitHub page of the project with the most recent version is https://github.com/fangohr/finmag.

- This is a working prototype which is not polished, with some (in large parts outdated) attempts at documentation. There is also some outdated code in the repository.

- We do not consider the codebase, documentation, and other content of sufficient quality to encourage uptake in the community. (Experts are welcome!) This is primarily a resource problem.

- Does not execute efficiently in parallel (time integration is serial).

- There is no support available.

- Contributions and pull requests to both the code and documentation are welcome, but no promise can be made that these will be reviewed and/or integrated.

- The code has been used for a number of scientific studies and publications (see the [Publications](#Publications) section).

- The repository may well be of historical value and probably captures some of the typical research software engineering challenges. (We should write up a summary of our gathered experiences.)

- There has not been dedicated funding to support the software development.

### Installation / Using the tool via Docker (python2)

There is a dedicated organisation on [DockerHub](https://hub.docker.com/) named [`finmag`](https://hub.docker.com/u/finmag/). We provide pre-built images in the [`finmag/finmag`](https://hub.docker.com/r/finmag/finmag/) repository. More information about Docker, as well as on how to install it on your system, can be found [here](https://www.docker.com/).

#### Getting the image

The easiest way to get the most recent image is by pulling it from the DockerHub [`finmag/finmag`](https://hub.docker.com/r/finmag/finmag/) repository

    $ docker pull finmag/finmag:latest

Alternatively, you can navigate to `install/docker/latest` and run `make pull`. You can also build it on your own machine by navigating to `install/docker/latest`, and running

    $ make build

#### Testing

After you pulled/built the `finmag/finmag` image, you can test it with

    $ docker run -ti -w="/finmag" --rm finmag/finmag bash -c "py.test -v"

or by running `make test` in `install/docker/latest` directory.

#### Running the container

To run your Finmag code inside Docker, please navigate to the directory where your `my-finmag-script.py` file is (`cd path/to/your/file`) and run

    $ docker run -ti -v $(pwd):/io --rm finmag/finmag bash -c "python my-finmag-script.py"

If you want to run code interactively inside the container, then you can start with

    $ docker run -ti -v $(pwd):/io --rm finmag/finmag

#### Finmag dependencies container

Docker image which contains all of the dependencies necessary to run finmag is hosted on DockerHub as `finmag/finmag:dependencies`. Similar to previous sections, if you navigate to `install/docker/dependencies`, you can run `make pull`, `make run`, etc.

#### Installing on host

More detailed comments on the installation of finmag on a host machine are in [`install/README.md`](install/README.md).

## Binder (currently using python2 version)

If you want to try using Finmag in the cloud you can do it on [Binder](https://mybinder.org/v2/gh/fangohr/finmag/HEAD?filepath=binder%2Findex.ipynb). This does not require you to have anything installed and no files will be created on your machine. You only need a web browser.

## Documentation

The documentation in the form of [Jupyter](http://jupyter.org/) notebooks is available in [`doc/ipython_notebooks_src`](doc/ipython_notebooks_src) directory. Most of these notebooks are for the older versions and don't run on `main`. The ones updated so far are `tutorial-macrogeometry-1d`, `tutorial-nmag-example-2.18` and `tutorial-spin-waves-in-periodic-system`. The documentation of the `main` branch is in [`docs`](docs/README.md).

## How to cite

If you use Finmag in your research, please cite it as

- Marc-Antonio Bisotti, Marijan Beg, Weiwei Wang, Maximilian Albert, Dmitri Chernyshenko, David Cortés-Ortuño, Ryan A. Pepper, Mark Vousden, Rebecca Carey, Hagen Fuchs, Anders Johansen, Gabriel Balaban, Leoni Breth, Thomas Kluyver, and Hans Fangohr. FinMag: finite-element micromagnetic simulation tool (Version 0.1). Zenodo. DOI: http://doi.org/10.5281/zenodo.1216011

## License

Finmag is licensed under the BSD 3-Clause "New" or "Revised" License. For details, please refer to the [LICENSE](LICENSE) file. However, portions of the source code (e.g. src/util/numpy.h) are subject to the Boost Software License.

## Support

We do not provide support for Finmag. However, you are welcome to raise an issue in the GitHub [fangohr/finmag](https://github.com/fangohr/finmag) repository, but no promise can be made that the issue will be addressed.

## Publications

Finmag was used to run micromagnetic simulations in the following publications (in reversed chronological order):

- M. Beg, R. A. Pepper, D. Cortés-Ortuño, B. Atie, M. A. Bisotti, G. Downing, T. Kluyver, O. Hovorka, H. Fangohr. Stable and manipulable Bloch point. [Scientific Reports 9, 7959](https://doi.org/10.1038/s41598-019-44462-2) (2019). (arXiv:1808.10772)

- R. A. Pepper, M. Beg, D. Cortés-Ortuño, T. Kluyver, M.-A. Bisotti, R. Carey, M. Vousden, M. Albert, W. Wang, O. Hovorka, and H. Fangohr. Skyrmion states in thin confined polygonal nanostructures. [Journal of Applied Physics 9, 093903](http://aip.scitation.org/doi/10.1063/1.5022567) (2018). (arXiv:1801.03275)

- D. Cortés-Ortuño, W. Wang, M. Beg, R. A. Pepper, M.-A. Bisotti, R. Carey, M. Vousden, T. Kluyver, O. Hovorka, and H. Fangohr. Thermal stability and topological protection of skyrmions in nanotracks. [Scientific Reports 7, 4061](http://www.nature.com/articles/s41598-017-03391-8) (2017). (arXiv:1611.07079)

- M. Beg, M. Albert, M.-A. Bisotti, D. Cortés-Ortuño, W. Wang, R. Carey, M. Vousden, O. Hovorka, C. Ciccarelli, C. S. Spencer, C. H. Marrows, and H. Fangohr. Dynamics of skyrmionic states in confined helimagnetic nanostructures. [Physical Review B 95, 014433](http://link.aps.org/doi/10.1103/PhysRevB.95.014433) (2017). (arXiv:1604.08347)

- A. Baker, M. Beg, G. Ashton, M. Albert, D. Chernyshenko, W. Wang, S. Zhang, M.-A. Bisotti, M. Franchin, C. Lian Hu, R. L. Stamps, T. Hesjedal, and H. Fangohr. Proposal of a micromagnetic standard problem for ferromagnetic resonance simulations. [Journal of Magnetism and Magnetic Materials 421, 428-439](http://linkinghub.elsevier.com/retrieve/pii/S0304885316307545) (2017). (arXiv:1603.05419)

- P. J. Metaxas, M. Albert, S. Lequeux, V. Cros, J. Grollier, P. Bortolotti, A. Anane, and H. Fangohr. Resonant translational, breathing, and twisting modes of transverse magnetic domain walls pinned at notches. [Phys. Rev. B 93, 054414](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.93.054414) (2016).

- J. P. Fried, H. Fangohr, M. Kostylev, and P. J. Metaxas. Exchange-mediated, nonlinear, out-of-plane magnetic field dependence of the ferromagnetic vortex gyrotropic mode frequency driven by core deformation. [Phys. Rev. B 94, 224407](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.94.224407) (2016).

- R. Carey, M. Beg, M. Albert, M.-A. Bisotti, D. Cortés-Ortuño, M. Vousden, W. Wang, O. Hovorka, and H. Fangohr. Hysteresis of nanocylinders with Dzyaloshinskii-Moriya interaction. [Applied Physics Letters 109, 122401](http://scitation.aip.org/content/aip/journal/apl/109/12/10.1063/1.4962726) (2016). (arXiv:1606.05181)

- M. Sushruth, J. Ding, J. Duczynski, R. C. Woodward, R. A. Begley, H. Fangohr, R. O. Fuller, A. O. Adeyeye, M. Kostylev, and P. J. Metaxas. Resonance-Based Detection of Magnetic Nanoparticles and Microbeads Using Nanopatterned Ferromagnets. [Phys. Rev. Applied 6, 044005](https://journals.aps.org/prapplied/abstract/10.1103/PhysRevApplied.6.044005) (2016).

- M. Albert, M. Beg, D. Chernyshenko, M.-A. Bisotti, R. L. Carey, H. Fangohr, and P. J. Metaxas. Frequency-based nanoparticle sensing over large field ranges using the ferromagnetic resonances of a magnetic nanodisc. [Nanotechnology 27, 455502](http://stacks.iop.org/0957-4484/27/i=45/a=455502?key=crossref.2ac6ca2e40700c0c20b17814ae4f6a9d) (2016). (arXiv:1604.07277)

- M. Vousden, M. Albert, M. Beg, M.-A. Bisotti, R. Carey, D. Chernyshenko, D. Cortés-Ortuño, W. Wang, O. Hovorka, C. H. Marrows, and H. Fangohr. Skyrmions in thin films with easy-plane magnetocrystalline anisotropy. [Applied Physics Letters 108, 132406](http://aip.scitation.org/doi/10.1063/1.4945262) (2016). (arXiv:1602.02064)

- J. P. Fried and P. J. Metaxas. Localized magnetic fields enhance the field sensitivity of the gyrotropic resonance frequency of a magnetic vortex. [Phys. Rev. B 93, 064422](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.93.064422) (2016).

- M. Beg, R. Carey, W. Wang, D. Cortés-Ortuño, M. Vousden, M.-A. Bisotti, M. Albert, D. Chernyshenko, O. Hovorka, R. L. Stamps, and H. Fangohr. Ground state search, hysteretic behaviour, and reversal mechanism of skyrmionic textures in confined helimagnetic nanostructures. [Scientific Reports 5, 17137](http://www.nature.com/articles/srep17137) (2015). (arXiv:1312.7665)

- P. J. Metaxas, M. Sushruth, R. A. Begley,   J. Ding, R. C. Woodward, I. S. Maksymov, M. Albert, W. Wang, H. Fangohr, A. O. Adeyeye, and M. Kostylev. Sensing magnetic nanoparticles using nano-confined ferromagnetic resonances in a magnonic crystal. [Appl. Phys. Lett. 106, 232406](https://aip.scitation.org/doi/abs/10.1063/1.4922392) (2015).

- W. Wang, M. Albert, M. Beg, M.-A. Bisotti, D. Chernyshenko, D. Cortés-Ortuño, I. Hawke, and H. Fangohr. Magnon driven domain wall motion with Dzyaloshinskii-Moriya interaction. [Physical Review Letters 114, 087203](http://link.aps.org/doi/10.1103/PhysRevLett.114.087203) (2015). (arXiv:1406.5997)

- W. Wang, M. Beg, B. Zhang, W. Kuch, and H. Fangohr. Driving magnetic skyrmions with microwave fields. [Physical Review B (Rapid Communications) 92, 020403](http://link.aps.org/doi/10.1103/PhysRevB.92.020403) (2015). (arXiv:1505.00445)

- W. Wang, M. Dvornik, M.-A. Bisotti, D. Chernyshenko, M. Beg, M. Albert, A. Vansteenkiste, B. V. Waeyenberge, A. N. Kuchko, V. V. Kruglyak, and H. Fangohr. Phenomenological description of the nonlocal magnetization relaxation in magnonics, spintronics, and domain-wall dynamics. [Physical Review B 92, 054430](http://link.aps.org/doi/10.1103/PhysRevB.92.054430) (2015). (arXiv:1508.01478)

- B. Zhang, W. Wang, M. Beg, H. Fangohr, and W. Kuch. Microwave-induced dynamic switching of magnetic skyrmion cores in nanodots. [Applied Physics Letters 106, 102401](http://scitation.aip.org/content/aip/journal/apl/106/10/10.1063/1.4914496) (2015). (arXiv:1503.02869)

## Acknowledgements

- EPSRC’s [Doctoral Training Centre in Complex System Simulation](http://www.icss.soton.ac.uk) (EP/G03690X/1),

- EPSRC's [Centre for Doctoral Training in Next Generation Computational Modelling](http://ngcm.soton.ac.uk) (#EP/L015382/1),

- Horizon 2020 European Research Infrastructure project [OpenDreamKit](http://opendreamkit.org/) (676541),

- EPSRC's [Programme grant on Skyrmionics](https://www.skyrmions.ac.uk/) (EP/N032128/1),

- The [Gordon and Betty Moore Foundation](https://www.moore.org/) through Grant GBMF #4856, by the Alfred P. Sloan Foundation and by the Helmsley Trust.

## See also

- [Fidimag](https://github.com/computationalmodelling/fidimag): finite-difference micromagnetic simulation tool
