#!/usr/bin/env bash
#
# Release tigramite to PyPI.
# -----------------------------------------------------------------------------
# tigramite is a PURE-PYTHON package (no C/Cython extensions, no ext_modules in
# setup.py), so the build produces a single universal wheel:
#     tigramite-<version>-py3-none-any.whl
# The old `auditwheel` / `manylinux` repair steps only apply to wheels that
# contain compiled binaries, so they have been removed.
#
# Usage:
#     ./scripts/release_on_pip.sh            # build + upload to PyPI
#     ./scripts/release_on_pip.sh testpypi   # build + upload to TestPyPI (dry run)
#     ./scripts/release_on_pip.sh build      # build + twine check only, no upload
#
# Publishing a GitHub release uploads that version automatically
# (.github/workflows/pypi.yml). Use this script for versions without a GitHub
# release; if a version is already on PyPI, the workflow skips it.
#
# Prerequisites:
#   - The new version number is already bumped in setup.py.
#   - The developer branch has been merged into master on GitHub.
#   - The docs are no longer committed. Merging into master runs the
#     "Pages" workflow (.github/workflows/pages.yml), which builds them and
#     deploys them to https://jakobrunge.github.io/tigramite/ (requires
#     Settings -> Pages -> Source: "GitHub Actions", set once).
#   - A PyPI API token is configured. Either:
#       * put it in ~/.pypirc, or
#       * export the env vars below before running:
#             export TWINE_USERNAME=__token__
#             export TWINE_PASSWORD=pypi-XXXXXXXX...   (your API token)
# -----------------------------------------------------------------------------

set -euo pipefail

# --- Config ------------------------------------------------------------------
homename="jakobrunge"
REPO_URL="https://github.com/${homename}/tigramite.git"
BRANCH="master"
WORKROOT="${HOME}/work/code/tigramitepypi"
PYTHON_VERSION="3.11"

# Upload target: "pypi" (default), "testpypi" (dry run), or "build" (no upload).
TARGET="${1:-pypi}"

# --- Clean checkout of master ------------------------------------------------
mkdir -p "${WORKROOT}"
CLONE_DIR="${WORKROOT}/tigramite-release"
rm -rf "${CLONE_DIR}"
git clone --branch "${BRANCH}" --depth 1 "${REPO_URL}" "${CLONE_DIR}"
cd "${CLONE_DIR}"

# Read the version straight from setup.py so it is never out of sync.
VERSION="$(python -c "import re; print(re.search(r'version=[\"\x27]([^\"\x27]+)[\"\x27]', open('setup.py').read()).group(1))")"
echo ">>> Releasing tigramite version ${VERSION} (target: ${TARGET})"

# --- Isolated conda environment ----------------------------------------------
# A minimal env is enough to build a pure-python package and upload it.
ENV_NAME="tigramite-release-${VERSION//./-}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
conda activate "${ENV_NAME}"

# Modern build/upload toolchain (PEP 517).
pip install --upgrade pip build twine

# --- Build -------------------------------------------------------------------
# Start from a clean slate so we never re-upload stale artifacts (PyPI rejects
# duplicate filenames).
rm -rf dist build ./*.egg-info
python -m build                       # -> dist/*.whl and dist/*.tar.gz

# Validate metadata and long-description rendering before uploading.
twine check dist/*

# --- Upload ------------------------------------------------------------------
case "${TARGET}" in
  build)
    echo ">>> Build-only run. Artifacts in: ${CLONE_DIR}/dist"
    ls -l dist
    ;;
  testpypi)
    echo ">>> Uploading to TestPyPI ..."
    twine upload --repository testpypi dist/*
    echo ">>> Verify install with:"
    echo "    pip install -i https://test.pypi.org/simple/ tigramite==${VERSION}"
    ;;
  pypi)
    echo ">>> Uploading to PyPI ..."
    twine upload dist/*
    ;;
  *)
    echo "Unknown target '${TARGET}'. Use: pypi | testpypi | build" >&2
    exit 1
    ;;
esac

echo ">>> Done."

# -----------------------------------------------------------------------------
# Conda release (after the PyPI upload).
# tigramite is on conda-forge (https://github.com/conda-forge/tigramite-feedstock).
#
#   1. A few hours after the PyPI upload, the conda-forge bot opens a pull
#      request on the feedstock that updates the version and sha256.
#   2. Check recipe/meta.yaml in that pull request against setup.py: the
#      python_min and the run requirements (numpy, scipy, joblib, six) are
#      not updated by the bot.
#   3. A feedstock maintainer merges the pull request; conda-forge then
#      builds and uploads the package. To become a maintainer, open an issue
#      on the feedstock titled "@conda-forge-admin, please add user @<handle>".
# -----------------------------------------------------------------------------
