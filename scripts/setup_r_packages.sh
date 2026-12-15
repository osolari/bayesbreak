#!/usr/bin/env bash
# Install the R packages that conda-forge does not provide into the active
# environment's R library: lowpassFilter and stepR (SMUCE).
#
# Run inside the environment created from environment.yml (it supplies R,
# Rcpp, digest, R.cache and the compilers):
#
#   micromamba activate bayesbreak    # or: conda activate bayesbreak
#   bash scripts/setup_r_packages.sh
#
# Versions are pinned. Each source is taken from CRAN; where CRAN is not
# reachable, from the read-only GitHub mirror of CRAN (github.com/cran), which
# serves the same package sources tagged by version.
set -euo pipefail

declare -a PKGS=("lowpassFilter 1.0-2" "stepR 2.1-11")

if ! command -v Rscript >/dev/null 2>&1; then
  echo "Rscript not found: activate the environment from environment.yml first." >&2
  exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

for spec in "${PKGS[@]}"; do
  read -r pkg ver <<<"$spec"
  have="$(Rscript -e "cat(tryCatch(packageVersion('$pkg') == '$ver', error=function(e) FALSE))")"
  if [[ "$have" == "TRUE" ]]; then
    echo "$pkg $ver already installed"
    continue
  fi
  tarball="$work/${pkg}_${ver}.tar.gz"
  urls=(
    "https://cloud.r-project.org/src/contrib/${pkg}_${ver}.tar.gz"
    "https://cloud.r-project.org/src/contrib/Archive/${pkg}/${pkg}_${ver}.tar.gz"
    "https://github.com/cran/${pkg}/archive/refs/tags/${ver}.tar.gz"
  )
  ok=0
  for url in "${urls[@]}"; do
    if curl -fsSL --retry 2 -o "$tarball" "$url"; then
      echo "downloaded $pkg $ver from $url"
      ok=1
      break
    fi
  done
  if [[ "$ok" -eq 1 ]]; then
    R CMD INSTALL "$tarball"
    continue
  fi
  # Last resort: a git clone of the tagged version from the GitHub mirror of CRAN.
  src="$work/${pkg}-src"
  if (cd "$work" && git clone --quiet --depth 1 --branch "$ver" "https://github.com/cran/${pkg}" "$src"); then
    echo "cloned $pkg $ver from github.com/cran/${pkg}"
    R CMD INSTALL "$src"
  else
    echo "could not obtain $pkg $ver" >&2
    exit 1
  fi
done

Rscript -e 'for (p in c("DNAcopy", "lowpassFilter", "stepR")) cat(p, as.character(packageVersion(p)), "\n")'
