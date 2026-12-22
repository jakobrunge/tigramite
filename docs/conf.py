# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
from datetime import datetime

# Make the tigramite package importable for autodoc. This file lives in docs/,
# so the repository root (containing the ``tigramite`` package) is one level up.
sys.path.insert(0, os.path.abspath(".."))

# -- Project information ------------------------------------------------------

project = "Tigramite"
author = "Jakob Runge"
copyright = "%d, Jakob Runge" % datetime.now().year

# The version is read from setup.py, so the docs show it without installing the
# package (the docs builds only install docs/requirements.txt).
import re

with open(os.path.join(os.path.dirname(__file__), "..", "setup.py"),
          encoding="utf-8") as _f:
    _match = re.search(r'version\s*=\s*["\']([^"\']+)["\']', _f.read())
release = _match.group(1) if _match else ""
version = release

# -- General configuration ----------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.githubpages",
    "sphinx_copybutton",
    "myst_nb",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Autodoc / autosummary ----------------------------------------------------

# Generate stub pages for any autosummary directive that uses ``:toctree:``.
autosummary_generate = True
autodoc_member_order = "bysource"

# Heavy / optional dependencies are mocked so the documentation builds (e.g. on
# Read the Docs) without having to install the full GPU/Torch stack.
autodoc_mock_imports = [
    "torch",
    "gpytorch",
    "linear_operator",
]

# -- Napoleon (NumPy-style docstrings) ----------------------------------------

napoleon_google_docstring = False
napoleon_numpy_docstring = True
# Render "Attributes" sections as a per-class field list instead of separate
# attribute entries. Several classes document the same attribute names (N, T,
# ...), and as separate entries every word "N" or "T" in a type such as
# "array of shape (N, N, tau_max+1)" became an ambiguous cross-reference.
napoleon_use_ivar = True

# -- MyST / notebooks ---------------------------------------------------------

# Render stored notebook outputs; never execute notebooks during the build
# (they require data and are slow).
nb_execution_mode = "off"
myst_enable_extensions = ["dollarmath", "amsmath"]
suppress_warnings = ["mystnb.unknown_mime_type"]

# -- Intersphinx --------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}

# -- HTML output --------------------------------------------------------------

html_theme = "furo"
html_static_path = ["_static"]
html_title = ("Tigramite %s documentation" % release).replace("  ", " ")
