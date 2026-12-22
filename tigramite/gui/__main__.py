"""Start the tigramite GUI: ``tigramite-gui`` or ``python -m tigramite.gui``."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0

import os
import sys


def main(argv=None):
    """Run the Streamlit app (opens a browser tab)."""
    try:
        from streamlit.web import cli
    except ImportError:
        print("The tigramite GUI needs Streamlit: pip install 'tigramite[gui]'")
        return 1
    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.py')
    args = list(sys.argv[1:] if argv is None else argv)
    sys.argv = ['streamlit', 'run', app,
                '--client.toolbarMode', 'minimal',
                '--browser.gatherUsageStats', 'false'] + args
    return cli.main()


if __name__ == '__main__':
    sys.exit(main())
