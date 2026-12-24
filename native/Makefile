# FinMag - a thin layer on top of FEniCS to enable micromagnetic multi-physics simulations
# Copyright (C) 2012 University of Southampton
# Do not distribute
#
# CONTACT: h.fangohr@soton.ac.uk
#
# AUTHOR(S) OF THIS FILE: Dmitri Chernyshenko (d.chernyshenko@soton.ac.uk)

#######################################
# This makefile compiles the finmag extension module.
#
# Adjustable options are below.
#
all : parallel
# Read the automatically generated dependency files (per-env object tree)
-include $(shell find obj -name \*.d 2>/dev/null)
#######################################
#  Configurable options
#
# Python executable used for native builds.
PYTHON ?= python
PYTHON_CONFIG ?= $(PYTHON)-config
PYTHON_BOOST_TAG := py$(shell $(PYTHON) -c 'import sys; print("{}{}".format(sys.version_info[0], sys.version_info[1]))')
PYTHON_PREFIX := $(shell $(PYTHON) -c 'import sys; print(sys.prefix)')
# macOS (Darwin, Apple Silicon) support for the DOLFINx lane. Every Darwin
# difference below sits in an `ifeq ($(UNAME_S),Darwin)` branch, so the Linux
# build commands are unchanged.
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
# conda-forge's cxx-compiler 2.x on macOS ships no activation script, so CXX
# is not exported and make would fall back to its built-in `g++` -- on macOS
# that is Apple clang, which rejects -fopenmp. Use the environment's clang++
# (configured by its .cfg file with the prefix include/lib/rpath) unless CXX
# was set explicitly.
ifeq ($(origin CXX),default)
CXX := $(PYTHON_PREFIX)/bin/clang++
endif
# conda's clang needs the macOS SDK; the old activation scripts exported it.
# Exported so the treecode_bem setup.py build (also conda clang) sees it too.
ifeq ($(SDKROOT),)
export SDKROOT := $(shell xcrun --sdk macosx --show-sdk-path 2>/dev/null)
endif
# The treecode_bem setup.py build runs with CFLAGS overridden, which drops
# Python's own -O2. On Linux, conda's compiler activation still supplies -O2
# through CPPFLAGS; macOS has no activation script, so pass it here (otherwise
# the treecode kernels are compiled at -O0).
TREECODE_CFLAGS = -O2
endif
# A `python-config` is usable ONLY if it belongs to the same interpreter as
# $(PYTHON). Conda/pixi environments ship `python3-config` and
# `pythonX.Y-config` but often NOT a bare `python-config`, so an unchecked
# `command -v python-config` silently finds the SYSTEM one. That is not a
# cosmetic mismatch: its `--includes` then point at the system Python headers
# (e.g. /usr/include/python3.14 on Arch) while the module is linked against
# this environment's libboost_pythonXY and imported by this environment's
# interpreter (3.12). Boost.Python compiled against the wrong CPython C-API
# sees a different PyTuple/vectorcall layout, so arguments arrive SHIFTED BY
# ONE -- every np_array converter then rejects its argument ("did not match
# C++ signature") and longer signatures segfault in find_instance_impl. The
# modules still import cleanly, so the damage only surfaces as unexplained
# native test failures. CI never hit this because its runners have no system
# `python-config` at all and so already took the sysconfig branch below.
# Comparing --prefix rejects a foreign python-config and falls back to that
# same (CI-proven) branch; a venv whose python-config reports the base prefix
# also lands on the fallback, which is correct there too. [Claude Opus 5]
PYTHON_CONFIG_EXISTS := $(shell command -v $(PYTHON_CONFIG) >/dev/null 2>&1 && \
    [ "$$($(PYTHON_CONFIG) --prefix 2>/dev/null)" = "$(PYTHON_PREFIX)" ] && echo 1 || echo 0)
# Per-environment build tag keyed on the active Python prefix. The legacy
# (libdolfin, NumPy-1 ABI) and DOLFINx (NumPy-2, -DFINMAG_NO_DOLFIN) builds
# compile shared units such as np_array.cc with incompatible ABIs; keying the
# object tree and the precompiled header on this tag guarantees they can never
# share an output path and be silently cross-linked into the wrong env. [Claude
# Opus 4.8]
PYTHON_PREFIX_TAG := $(subst /,_,$(patsubst /%,%,$(PYTHON_PREFIX)))
OBJ_DIR := obj/$(PYTHON_PREFIX_TAG)
NUMPY_INCLUDE_DIR := $(shell $(PYTHON) -c 'import numpy; print(numpy.get_include())')
ifeq ($(UNAME_S),Darwin)
# macOS shared libraries are .dylib, not .so.
DETECTED_BOOST_PYTHON_LIB := $(shell find "$(PYTHON_PREFIX)/lib" -maxdepth 1 -type f -name 'libboost_python*.dylib' | sed -n '1s|.*/lib||;1s|\.dylib$$||p')
else
DETECTED_BOOST_PYTHON_LIB := $(shell find "$(PYTHON_PREFIX)/lib" -maxdepth 1 -type f -name 'libboost_python*.so*' | sed -n '1s|.*/lib||;1s|\.so.*||p')
endif
# Managed environments often ship a different Boost.Python soname from the
# old Debian-based `boost_python-pyXY` pattern, so detect it from the active
# prefix first and only fall back to the historical name. [Codex GPT-5.4]
ifeq ($(strip $(DETECTED_BOOST_PYTHON_LIB)),)
BOOST_PYTHON_LIB ?= boost_python-$(PYTHON_BOOST_TAG)
else
BOOST_PYTHON_LIB ?= $(DETECTED_BOOST_PYTHON_LIB)
endif

# Fenics 2016.2 broke the building by changing where ufc.h is located.
UFC_INC=$(shell if [ -f /usr/include/ufc.h ]; then echo -I/usr/include; else echo -I/usr/lib/python2.7/dist-packages/ffc/backends/ufc/; fi)
# The directory where to place the extension modules
MODULE_DIR = ../src/finmag/native
# Detect a DOLFINx environment (Python 3.12, no legacy DOLFIN/SUNDIALS) by
# whether `dolfinx` is importable, not by the environment's name: the pixi
# DOLFINx environment is now `default` (`.pixi/envs/default`). find_spec only
# locates the package, it does not import it. Its prefix also contains
# "/.pixi/", so this must be checked before the general pixi branch below.
# [Claude Opus 5.5]
IS_DOLFINX_ENV := $(shell $(PYTHON) -c 'import importlib.util as u; print("yes" if u.find_spec("dolfinx") else "")' 2>/dev/null)
# The first pixi probe targets import/construction and SciPy-backed stepping,
# so build only the native paths needed for the current pixi milestone and
# fold Sundials back in as that port becomes viable. [Codex GPT-5.4]
# [Codex GPT-5.4]
ifneq ($(IS_DOLFINX_ENV),)
# DOLFINx env: the array-only FK BEM surface (Task 11a) plus the dolfin-free
# native Sundials/CVODE wrapper (Task 20). Neither carries libdolfin or
# SWIG-DOLFIN; the sundials module is the array/callback CVODE wrapper compiled
# with -DFINMAG_NO_DOLFIN, linking only conda-forge SUNDIALS-7 (no -ldolfin).
# Task 23 adds the Cython treecode/PBC BEM module (treecode_bem.so): pure-C
# kernels + NumPy-facing Cython, built by its own setup.py rule below (no
# libdolfin, no Boost.Python, no PCH/object-tree participation). [Claude Opus 4.8]
MODULES = bem_arrays.so sundials.so treecode_bem.so fmm.so
else ifneq ($(findstring /.pixi/,$(PYTHON_PREFIX)),)
MODULES = sundials.so llg.so llb.so
else
# The list of extension modules to build
MODULES = sundials.so llg.so llb.so fast_sum_lib.so neb.so #cvode_petsc.so
endif
# The directory to store the precompiled header file (per-env; see OBJ_DIR).
PRECOMPILED_HEADER_DIR ?= /tmp/$(USER)/finmag-pch/$(PYTHON_PREFIX_TAG)/$(abspath .)
# Name of the binary that runs all unit tests
UNIT_TEST_BINARY=$(MODULE_DIR)/run_ci_tests.bin
# Directory for CI unit test results
UNIT_TEST_RESULTS_DIR=../test-reports/boost
UNIT_TEST_RESULTS_FILE=$(UNIT_TEST_RESULTS_DIR)/run_ci_tests_output.xml
# Explicit dependencies to tell how the module files are linked
SUNDIALS_NVECTOR_SO=-lsundials_nvecserial

$(MODULE_DIR)/sundials.so : $(OBJ_DIR)/src/sundials/py_sundials_module.o $(OBJ_DIR)/src/util/np_array.o $(OBJ_DIR)/src/sundials/numpy_malloc.o
ifneq ($(findstring /.pixi/,$(PYTHON_PREFIX)),)
# Modern SUNDIALS splits CVODE, linear solvers, and matrix backends into
# separate shared libraries, so link the wrapper against the actively used
# SUNLINSOL/SUNMATRIX components as well. [Codex GPT-5.4]
sundials_LDFLAGS =-lsundials_cvode -lsundials_core -lsundials_sunlinsoldense -lsundials_sunlinsollapackdense -lsundials_sunlinsolband -lsundials_sunlinsollapackband -lsundials_sunlinsolspgmr -lsundials_sunlinsolspbcgs -lsundials_sunlinsolsptfqmr -lsundials_sunmatrixdense -lsundials_sunmatrixband -llapack $(SUNDIALS_NVECTOR_SO) -lboost_thread 
else
sundials_LDFLAGS =-lsundials_cvode -llapack $(SUNDIALS_NVECTOR_SO) -lboost_thread
endif

#SUNDIALS_CUSTOM=-I$(SUNDIALS_PATH)/include -Wl,-rpath, -Wl,-L$(SUNDIALS_PATH)/lib
#$(MODULE_DIR)/sundials_p.so : src/sundials_p/py_cvode_module.o src/util/np_array.o src/util/swig_dolfin.o
#sundials_p_LDFLAGS = $(SUNDIALS_CUSTOM) -lsundials_cvode -lsundials_nvecserial -lsundials_nvecparallel -llapack -ldolfin -lboost_thread

$(MODULE_DIR)/llg.so : $(OBJ_DIR)/src/llg/py_llg_module.o $(OBJ_DIR)/src/util/np_array.o $(OBJ_DIR)/src/util/swig_dolfin.o $(OBJ_DIR)/src/llg/bem.o $(OBJ_DIR)/src/llg/llg.o $(OBJ_DIR)/src/llg/heun.o $(OBJ_DIR)/src/llg/energy.o
llg_LDFLAGS = -L$(INSTALL_PATH)/lib -ldolfin

# Array-only FK/GCR BEM module for the DOLFINx env: links no libdolfin and no
# SWIG-DOLFIN converters, only the plain NumPy array helper. [Claude Opus 4.8]
$(MODULE_DIR)/bem_arrays.so : $(OBJ_DIR)/src/llg/bem_arrays.o $(OBJ_DIR)/src/util/np_array.o
bem_arrays_LDFLAGS =

$(MODULE_DIR)/llb.so : $(OBJ_DIR)/src/llb/py_llb_module.o $(OBJ_DIR)/src/util/np_array.o $(OBJ_DIR)/src/llb/material.o $(OBJ_DIR)/src/llb/llb.o $(OBJ_DIR)/src/llb/sllg.o $(OBJ_DIR)/src/llb/sllg_stt.o $(OBJ_DIR)/src/llb/mt19937.o

$(MODULE_DIR)/neb.so : $(OBJ_DIR)/src/neb/py_neb_module.o $(OBJ_DIR)/src/util/np_array.o $(OBJ_DIR)/src/neb/helper.o

#$(MODULE_DIR)/fast_sum_lib.so:
#	cd src/fast_sum_lib && $(PYTHON) setup.py build_ext --inplace
#	install src/fast_sum_lib/fast_sum_lib.so ../src/finmag/native

# Treecode/PBC BEM Cython extension (Task 23). Built via its own setuptools +
# cythonize setup.py, using the same $(PYTHON) as the rest of the native build.
# The compiled object files go into a per-env build-temp under the per-prefix
# OBJ_DIR (Task 11b hygiene: legacy and DOLFINx builds never share ABI output
# paths); the ABI-tagged .so (e.g. treecode_bem.cpython-312-*.so) is produced
# in-place and installed into the module dir. Any stale untagged .so is removed
# first so the glob install can never pick up a wrong-ABI artifact. [Claude
# Opus 4.8]
#
# The built module links against its environment (RPATH into <prefix>/lib),
# so it must rebuild when the environment prefix changes, as the Boost.Python
# modules do through their per-prefix object files. A marker file in the
# per-prefix build-temp provides that: a new prefix has no marker yet, so
# make creates it and rebuilds the module. `--force` makes setuptools rebuild
# too rather than trust anything it cached. Checked by
# src/finmag/tests/test_native_build_prefix.py. [Claude Opus 5.5]
TREECODE_PREFIX_MARKER = $(OBJ_DIR)/treecode_bem/prefix-marker
$(TREECODE_PREFIX_MARKER):
	mkdir -p $(dir $@)
	echo "$(PYTHON_PREFIX)" > $@

$(MODULE_DIR)/treecode_bem.so: src/treecode_bem/treecode_bem_I.c  src/treecode_bem/treecode_bem_II.c src/treecode_bem/common.c src/treecode_bem/bem_pbc.c src/treecode_bem/treecode_bem_lib.pyx $(TREECODE_PREFIX_MARKER)
	rm -f src/treecode_bem/treecode_bem*.so $(MODULE_DIR)/treecode_bem*.so
	cd src/treecode_bem && CFLAGS=$(TREECODE_CFLAGS) $(PYTHON) setup.py build_ext --inplace --force --build-temp $(abspath $(OBJ_DIR))/treecode_bem
	install src/treecode_bem/treecode_bem*.so ../src/finmag/native
	cp src/treecode_bem/treecode_bem*.so $@

# FMM boundary operator for demag: a plain C interface loaded with ctypes, so it
# needs neither Python nor Boost. The operators_*.cpp files are generated,
# already unrolled code (see src/fmm/generate_operators.py): -O2 is enough.
FMM_OBJECTS = $(patsubst src/%.cpp,$(OBJ_DIR)/src/%.o,$(wildcard src/fmm/*.cpp)) $(OBJ_DIR)/src/fmm/lindholm.o
FMM_CFLAGS = -O2 $(filter -m%,$(CFLAGS_OPT)) -fPIC -fopenmp -MMD -MP -Wall
$(OBJ_DIR)/src/fmm/%.o: src/fmm/%.cpp Makefile
	@mkdir -p $(dir $@)
	$(CXX) -std=gnu++14 $(FMM_CFLAGS) -c $< -o $@
$(OBJ_DIR)/src/fmm/lindholm.o: src/treecode_bem/common.c Makefile
	@mkdir -p $(dir $@)
	$(CXX) -x c $(FMM_CFLAGS) -c $< -o $@
$(MODULE_DIR)/fmm.so: $(FMM_OBJECTS)
	$(CXX) $^ -shared -fopenmp -L$(PYTHON_PREFIX)/lib $(LDFLAGS_MODULE) -o $@

#$(MODULE_DIR)/cvode_petsc.so: src/cvode/cvode_petsc.pxd  src/cvode/cvode_petsc.pyx src/cvode/llg.c src/cvode/llg.h src/cvode/llg_petsc.pyx
#	cd src/cvode && $(PYTHON) setup.py build_ext --inplace
#	install src/cvode/cvode_petsc.so ../src/finmag/native
#	install src/cvode/llg_petsc.so ../src/finmag/native

$(UNIT_TEST_BINARY): $(OBJ_DIR)/tests/run_ci_tests.o $(OBJ_DIR)/src/util/np_array.o $(OBJ_DIR)/src/sundials/tests/sundials_tests.o $(OBJ_DIR)/src/sundials/numpy_malloc.o
run_ci_tests_LDFLAGS=-lboost_prg_exec_monitor -lboost_system -lboost_unit_test_framework $(SUNDIALS_NVECTOR_SO) -L$(INSTALL_PATH)/lib -ldolfin

#######################################
# Other variables
#
# The list of output binary files to link
BUILD_TARGETS = $(addprefix $(MODULE_DIR)/,$(MODULES))
# The list of source files to be compiled
ifneq ($(IS_DOLFINX_ENV),)
# DOLFINx env: the array-only BEM kernel, the NumPy array helper, and the
# dolfin-free native Sundials/CVODE wrapper (Task 20). None of these units pull
# dolfin.h (they are compiled with -DFINMAG_NO_DOLFIN); the sundials wrapper and
# numpy_malloc do pull the conda-forge SUNDIALS-7 headers, so -DFINMAG_NO_SUNDIALS
# is NOT set here. The SWIG-DOLFIN, LLG, LLB, and NEB units remain excluded so
# nothing pulls dolfin.h. The Boost.Test `sundials_tests.cc` unit is excluded --
# it belongs to the legacy run_ci_tests.bin target, not the module set. [Claude
# Opus 4.8]
SOURCES = src/llg/bem_arrays.cc src/util/np_array.cc \
          src/sundials/py_sundials_module.cc src/sundials/numpy_malloc.cc
else ifneq ($(findstring /.pixi/,$(PYTHON_PREFIX)),)
# bem_arrays.cc is the DOLFINx-only array surface; it is compiled but never
# linked into any legacy module, so exclude it here to avoid ABI noise. [Claude
# Opus 4.8]
SOURCES = $(filter-out src/llg/bem_arrays.cc,$(shell find src/llg src/util src/sundials -name \*.cc))
else
SOURCES = $(filter-out %/bem_arrays.cc,$(shell find src tests -name \*.cc))
endif
# The list of object files to be compiled (in the per-env object tree)
OBJECT_FILES = $(addprefix $(OBJ_DIR)/,$(patsubst %.cc,%.o,$(SOURCES)))

# The name of the precompiled header file.
PRECOMPILED_HEADER_FILE=$(PRECOMPILED_HEADER_DIR)/finmag_includes.h.gch
ifeq ($(UNAME_S),Darwin)
# clang does not reliably pick up a GCC-style .gch through `-include`, so on
# macOS force-include the real umbrella header instead (only four sources are
# compiled in the DOLFINx lane, so the precompiled header saves little).
CFLAGS_USE_PCH = -include $(abspath src)/finmag_includes.h
PCH_DEPENDENCY =
else
CFLAGS_USE_PCH = -include $(PRECOMPILED_HEADER_DIR)/finmag_includes.h
PCH_DEPENDENCY = $(PRECOMPILED_HEADER_FILE)
endif

######################
# Compilation flags
#
# N.B.: For building the Finmag binary distribution: replace
#       '-march=native' with '-march=x86-64 -mtune=generic' in
#       CFLAGS_OPT in order to have the most portable compiler flags
#       (which is important if the machine where the Finmag binary is
#       built is different from the one where it is going to be used
#       the machine where it is going to be used). We have this
#       setting in the finmag-dist repository, so this comment is just
#       to document these flags.
EIGEN_INCLUDE_DIR ?= $(shell if [ -d "$(PYTHON_PREFIX)/include/eigen3" ]; then echo "$(PYTHON_PREFIX)/include/eigen3"; else echo "/usr/include/eigen3"; fi)
ifeq ($(UNAME_S),Darwin)
# -mfpmath=sse is x86-only, and clang rejects it on arm64.
CFLAGS_OPT ?= -O3 -funroll-loops
else
CFLAGS_OPT ?= -O3 -funroll-loops -mfpmath=sse -march=native
endif
ifeq ($(UNAME_S),Darwin)
# Python extension modules on macOS must NOT link libpython: the interpreter
# provides those symbols at load time (see `-undefined dynamic_lookup` in
# LDFLAGS_MODULE below). Only headers, the prefix library dir and Boost.Python.
PYTHON_INCLUDES=$(shell $(PYTHON) -c 'import sysconfig; print("-I{}".format(sysconfig.get_config_var("INCLUDEPY")))')
CFLAGS_PYTHON=$(PYTHON_INCLUDES) -I$(EIGEN_INCLUDE_DIR) -fPIC -L$(PYTHON_PREFIX)/lib -l$(BOOST_PYTHON_LIB)
else ifeq ($(PYTHON_CONFIG_EXISTS),1)
CFLAGS_PYTHON=$(shell $(PYTHON_CONFIG) --includes) -I$(EIGEN_INCLUDE_DIR) -fPIC $(shell $(PYTHON_CONFIG) --ldflags) -l$(BOOST_PYTHON_LIB)
else
# Modern managed Python environments may omit python-config even though the
# headers and libpython are present through sysconfig. [Codex GPT-5.4]
PYTHON_INCLUDES=$(shell $(PYTHON) -c 'import sysconfig; print("-I{}".format(sysconfig.get_config_var("INCLUDEPY")))')
PYTHON_LDFLAGS=$(shell $(PYTHON) -c 'import sysconfig; libdir = sysconfig.get_config_var("LIBDIR"); ldversion = sysconfig.get_config_var("LDVERSION") or sysconfig.get_config_var("VERSION"); print("-L{} -lpython{}".format(libdir, ldversion))')
CFLAGS_PYTHON=$(PYTHON_INCLUDES) -I$(EIGEN_INCLUDE_DIR) -fPIC $(PYTHON_LDFLAGS) -l$(BOOST_PYTHON_LIB)
endif
# -rdynamic keeps private symbols in .so files, providing more detailed stack traces
# -MMD -MP generates .d dependency files
ifeq ($(UNAME_S),Darwin)
# -rdynamic is a GNU-ld option; OpenMP comes from conda-forge llvm-openmp.
CFLAGS_OTHER=-g -fopenmp -MMD -MP -std=c++0x
else
CFLAGS_OTHER=-g -rdynamic -fopenmp -MMD -MP -std=c++0x
endif
# The historical system builds used -Werror successfully, but modern managed
# environments surface many third-party header warnings outside Finmag's own
# code. Keep strict warnings on the legacy path and relax them for pixi-style
# prefixes. [Codex GPT-5.4]
ifneq ($(findstring /.pixi/,$(PYTHON_PREFIX)),)
CFLAGS_WARN=-Wall
else
CFLAGS_WARN=-Wall -Werror -Wno-error=unused-function -Wno-error=deprecated-declarations
endif
# Add the source code directory to the include path
# Managed environments such as pixi place third-party headers under the
# environment prefix instead of /usr/include, so add that include root too. [Codex GPT-5.4]
CFLAGS_INCLUDE=-I$(abspath src) -I$(PYTHON_PREFIX)/include -I$(NUMPY_INCLUDE_DIR)
# In the DOLFINx env libdolfin is unavailable, so compile with -DFINMAG_NO_DOLFIN
# to keep the umbrella header (finmag_includes.h) from pulling dolfin.h. SUNDIALS
# *is* available in this env (Task 20 added conda-forge sundials to the dolfinx
# feature), so -DFINMAG_NO_SUNDIALS is deliberately NOT set: the native CVODE
# wrapper (sundials.so) needs cvode.h, and the array-only bem_arrays unit is
# unaffected by cvode.h merely being included. This is part of CFLAGS_NOPCH so it
# also applies to the precompiled header build. [Claude Opus 4.8]
ifneq ($(IS_DOLFINX_ENV),)
CFLAGS_NODOLFIN = -DFINMAG_NO_DOLFIN
endif
CFLAGS_NOPCH=$(CFLAGS_OPT) $(CFLAGS_PYTHON) $(CFLAGS_OTHER) $(CFLAGS_WARN) $(CFLAGS_INCLUDE) $(CFLAGS_NODOLFIN)
CFLAGS=$(CFLAGS_NOPCH) $(CFLAGS_USE_PCH)

# The number of make jobs to run in parallel
ifeq ($(UNAME_S),Darwin)
N_SIMULTANEOUS_JOBS:=$(shell sysctl -n hw.ncpu)
else
N_SIMULTANEOUS_JOBS:=$(shell grep -ci processor /proc/cpuinfo)
endif

FINMAGDIST_REVISION ?= HEAD
# Read-only validation builds need native extensions without rewriting the
# tracked Python version module. Normal developer builds retain the historical
# behaviour unless this variable is set to 0. [Codex GPT-5]
WRITE_FINMAG_VERSION ?= 1

#REVISION_NR = $(shell hg id -n -r ${FINMAGDIST_REVISION})
REVISION_ID = $(shell git rev-parse ${FINMAGDIST_REVISION})

# TODO: This is probably not the best place for this target, but at
#       least it ensures that the version is re-generated whenever the
#       native code is compiled, so we are always up to date.
add_version: .add_version
.add_version: $(BUILD_TARGETS)
	@echo "FINMAG_VERSION: ${REVISION_ID}"
	@if [ "$(WRITE_FINMAG_VERSION)" = "1" ]; then \
		echo '__version__ = "${REVISION_ID}"' > ../src/finmag/__version__.py; \
	else \
		echo "Skipping tracked version-file update (WRITE_FINMAG_VERSION=0)"; \
	fi
	touch .add_version

# Builds the whole project
parallel:
	@echo ------------------
	@echo Building object files: $(OBJECT_FILES)
	@echo ------------------
	$(MAKE) -j $(N_SIMULTANEOUS_JOBS) object-files subprojects
	@echo ------------------
	@echo Linking: $(BUILD_TARGETS)
	@echo ------------------
	$(MAKE) -j $(N_SIMULTANEOUS_JOBS) build-targets

# Links the object files and creates the binaries
build-targets : $(BUILD_TARGETS) add_version

# Compiles the source files into object files
object-files : $(OBJECT_FILES)

# Builds subprojects that have separate makefiles
subprojects :

# Build the custom nvector_serial library
nvec_serial :
	@$(MAKE) -C src/sundials/nvec_serial

# Builds an object file from a .cc file into the per-env object tree
$(OBJ_DIR)/%.o : %.cc $(PCH_DEPENDENCY) Makefile
	@echo Building object file: $@
	@mkdir -p $(dir $@)
	@$(CXX) -c $< $(CFLAGS) $(MODULE_FLAGS) -o $@ ${UFC_INC}

# Creates the precompiled header file
pch: $(PRECOMPILED_HEADER_FILE)
$(PRECOMPILED_HEADER_FILE) : src/finmag_includes.h Makefile
	@echo Building precompiled header file: $@
	@mkdir -p $(PRECOMPILED_HEADER_DIR)
	@$(CXX) $(CFLAGS_NOPCH) -o $@ -c $< ${UFC_INC}

# Runs Boost.Test unit tests in native code
run-ci-tests:
	$(MAKE) -j $(NUM_PROCS) $(UNIT_TEST_BINARY)
	mkdir -p $(UNIT_TEST_RESULTS_DIR)
	./$(UNIT_TEST_BINARY) --output_format=XML --report_level=no --log_level=test_suite > $(UNIT_TEST_RESULTS_FILE)

# Removes all temporary files
clean:
	rm -f $(BUILD_TARGETS) $(PRECOMPILED_HEADER_FILE)
	rm -rf obj
	find . \( -name \*.o -o -name \*.d -o -name \*.o.nm -o -name \*.gen.cc -o -name \*.gen.h -o -name \*.so \) -exec rm {} +
	rm -f ./src/sundials/nvec_serial/.nvector_serial_custom_malloc_compiled
	rm -f .add_version

# Runs the native unit tests
test:
	$(MAKE) -j $(NUM_PROCS) parallel
	./$(UNIT_TEST_BINARY)

.PHONY: clean pch all object-files build-targets parallel run-ci-tests subprojects test

# Use .SECONDEXPANSION to use the per-library linking flags *_LDFLAGS
.SECONDEXPANSION:

# Links a Python extension module
ifeq ($(UNAME_S),Darwin)
# Resolve Python symbols from the loading interpreter, and find the
# environment's @rpath dylibs (SUNDIALS, Boost, LAPACK, OpenMP) at run time.
LDFLAGS_MODULE = -undefined dynamic_lookup -Wl,-rpath,$(PYTHON_PREFIX)/lib
endif
%.so :
	@echo Building shared library: $@
	$(CXX) $^ $(CFLAGS) $(MODULE_FLAGS) $($(patsubst %.so,%,$(notdir $@))_LDFLAGS) -shared -o $@ $(LDFLAGS_MODULE)

# Links a binary executable
%.bin :
	@echo Building binary: $@
	$(CXX) $^ $(CFLAGS) $(MODULE_FLAGS) $($(patsubst %.bin,%,$(notdir $@))_LDFLAGS) -o $@

# This target can be used to print Makefile variables (such as CFLAGS_OPT)
# from the command line, for example by saying 'make print-CFLAGS_OPT'.
print-%:
	@echo $($*)
