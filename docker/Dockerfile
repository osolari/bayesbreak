# syntax=docker/dockerfile:1
#
# BayesBreak: library, tests, experiment runners and the R comparators
# (CBS via Bioconductor DNAcopy, SMUCE via stepR, both through rpy2), from
# the same environment.yml as a local conda installation.
#
# Two targets:
#   base         (default) Python 3.13 + R 4.5 environment, BayesBreak installed in editable mode
#   manuscripts  base + TeX Live, to regenerate figures and build the paper and the book
#
# Build from the repository root:
#   docker build -f docker/Dockerfile -t bayesbreak:2.2.0 .
#   docker build -f docker/Dockerfile --target manuscripts -t bayesbreak:2.2.0-tex .
#
# Examples: docker/README.md.

ARG UBUNTU_VERSION=24.04

FROM ubuntu:${UBUNTU_VERSION} AS base

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    MAMBA_ROOT_PREFIX=/opt/mamba \
    ENV_PREFIX=/opt/env \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# git and curl are used by scripts/setup_r_packages.sh to fetch stepR and
# lowpassFilter when CRAN is unreachable.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl bzip2 git make \
 && rm -rf /var/lib/apt/lists/*

# micromamba (a single static binary) resolves environment.yml.
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/latest
RUN curl -fsSL "${MICROMAMBA_URL}" | tar -xj -C /usr/local bin/micromamba \
 && micromamba --version

# The conda environment first, so that source changes do not invalidate it.
COPY environment.yml /tmp/environment.yml
RUN micromamba create -y -p "${ENV_PREFIX}" -f /tmp/environment.yml \
 && micromamba clean -a -y

# R packages that conda-forge does not provide for R 4.5 (pinned versions).
COPY scripts/setup_r_packages.sh /tmp/setup_r_packages.sh
RUN micromamba run -p "${ENV_PREFIX}" bash /tmp/setup_r_packages.sh

WORKDIR /work/bayesbreak
COPY . /work/bayesbreak
RUN micromamba run -p "${ENV_PREFIX}" python -m pip install --no-deps --no-build-isolation -e . \
 && micromamba run -p "${ENV_PREFIX}" python -c "import bayesbreak, rpy2; print('bayesbreak', bayesbreak.__version__)" \
 && chmod -R a+rwX /work/bayesbreak

# Every command runs inside the activated environment (compilers, R_HOME).
ENTRYPOINT ["micromamba", "run", "-p", "/opt/env"]
CMD ["bash"]


FROM base AS manuscripts

# The TeX Live packages that the paper and the book need (pdfLaTeX via latexmk).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      latexmk lmodern poppler-utils \
      texlive-base texlive-latex-base texlive-latex-recommended texlive-latex-extra \
      texlive-fonts-recommended texlive-pictures texlive-science texlive-lang-greek \
 && rm -rf /var/lib/apt/lists/*
