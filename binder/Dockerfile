# Binder image for the current `main` (Python 3, DOLFINx); see the Binder
# section in README.md. Binder builds it with the repository root as context.
# The python2 version has its own binder/Dockerfile at the `python2` tag.
#
# Local test, from the repository root:
#   docker build -f binder/Dockerfile -t finmag-binder .
#   docker run --rm -p 8888:8888 finmag-binder jupyter lab --ip=0.0.0.0

# Same pixi version as the CI workflows.
FROM ghcr.io/prefix-dev/pixi:0.87.0-bookworm

# Binder runs the container as uid 1000 and expects the files in $HOME.
ENV USER=jovyan NB_UID=1000 HOME=/home/jovyan SHELL=/bin/bash
RUN useradd --create-home --uid ${NB_UID} --shell /bin/bash ${USER}
USER ${USER}
WORKDIR ${HOME}

# Dependencies first: this layer is reused until pixi.toml or pixi.lock change.
# Jupyter and matplotlib are only needed here, so they are not in pixi.toml.
COPY --chown=1000:1000 pixi.toml pixi.lock ./
RUN export PIXI_CACHE_DIR=/tmp/pixi-cache \
 && pixi install --locked \
 && pixi run --locked python -m pip install --no-cache-dir \
        jupyterlab==4.7.0 notebook==7.7.0 matplotlib==3.11.2 \
 && rm -rf /tmp/pixi-cache

# finmag itself. Two compile jobs: the Makefile would otherwise start one per
# CPU of the build machine, which can exhaust the memory of Binder's builder.
COPY --chown=1000:1000 . ./
RUN pixi run --locked dolfinx-install-editable \
 && pixi run --locked make -C native N_SIMULTANEOUS_JOBS=2 \
 && pixi run --locked dolfinx-provenance-check

# The modules are built, so `import finmag` need not run make.
ENV DISABLE_PYTHON_MAKE=1

# Activate the pixi environment for whatever command Binder starts, and for
# JupyterLab terminals (login shells, which reset PATH).
RUN pixi shell-hook --locked --shell bash > .finmag-env.sh \
 && echo '. "$HOME/.finmag-env.sh"' >> .profile
ENTRYPOINT ["/bin/bash", "-c", ". /home/jovyan/.finmag-env.sh && exec \"$@\"", "--"]
CMD ["jupyter", "lab", "--ip=0.0.0.0"]
