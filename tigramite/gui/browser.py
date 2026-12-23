"""Static web page that runs the tigramite GUI in the browser.

The page uses stlite (Streamlit on Pyodide): Python, tigramite and the app
run in the browser of the user; the data never leave their computer.
Write the page with::

    python -m tigramite.gui.browser OUTDIR [--wheel tigramite-...whl]

and serve OUTDIR as static files (e.g. GitHub Pages). Without ``--wheel``
the page installs tigramite from PyPI; with it, the wheel is copied next to
the page and installed from there.
"""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import argparse
import json
import os
import shutil

# stlite release used by the page (pinned; see https://github.com/whitphx/stlite)
STLITE_VERSION = '1.12.1'

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
<title>Tigramite</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@{version}/build/stlite.css">
<style>
  #loading {{ font-family: system-ui, sans-serif; color: #333; max-width: 40rem;
             margin: 4rem auto; padding: 0 1rem; line-height: 1.5; }}
</style>
</head>
<body>
<div id="root">
  <div id="loading">
    <h1>Tigramite</h1>
    <p>Loading Python and tigramite in your browser. The first start downloads
    about 50 MB and can take a minute; later starts are faster. Your data
    stays on your computer.</p>
  </div>
</div>
<script type="module">
import {{ mount }} from "https://cdn.jsdelivr.net/npm/@stlite/browser@{version}/build/stlite.js";
const requirement = {requirement};
mount({{
  requirements: [
    requirement.endsWith(".whl") ? new URL(requirement, location.href).href : requirement,
    "matplotlib", "scikit-learn", "pandas", "seaborn"],
  entrypoint: "streamlit_app.py",
  files: {{
    "streamlit_app.py": "from tigramite.gui.app import main\\nmain()\\n",
  }},
  streamlitConfig: {{
    "client.toolbarMode": "minimal",
  }},
}}, document.getElementById("root"));
</script>
</body>
</html>
"""


def write_site(outdir, wheel=None, requirement=None):
    """Write index.html (and the wheel) to outdir.

    Parameters
    ----------
    outdir : str
        Output directory.
    wheel : str, optional
        Path of a tigramite wheel to serve next to the page.
    requirement : str, optional
        Requirement for tigramite if no wheel is given (default: the
        installed version from PyPI).
    """
    os.makedirs(outdir, exist_ok=True)
    if wheel is not None:
        name = os.path.basename(wheel)
        shutil.copy(wheel, os.path.join(outdir, name))
        requirement = name
    elif requirement is None:
        from importlib.metadata import version
        requirement = 'tigramite==%s' % version('tigramite')
    page = PAGE.format(version=STLITE_VERSION,
                       requirement=json.dumps(requirement))
    with open(os.path.join(outdir, 'index.html'), 'w') as f:
        f.write(page)
    return os.path.join(outdir, 'index.html')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Write the static page of the tigramite browser GUI.')
    parser.add_argument('outdir')
    parser.add_argument('--wheel', default=None,
                        help='tigramite wheel to serve next to the page')
    parser.add_argument('--requirement', default=None,
                        help="tigramite requirement, e.g. 'tigramite==6.0.0.0'")
    args = parser.parse_args(argv)
    print(write_site(args.outdir, args.wheel, args.requirement))


if __name__ == '__main__':
    main()
