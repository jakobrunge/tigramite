"""
Install tigramite
"""
from setuptools import setup

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Define the minimal classes needed to install and run tigramite
INSTALL_REQUIRES =  ["numpy>=1.26", "scipy>=1.10.0", "six", "joblib>=1.2.0"]
# Define all the possible extras needed
EXTRAS_REQUIRE = {
    "all": [
        "scikit-learn>=1.2",  # Gaussian Process (GP) Regression
        "matplotlib>=3.7.0",  # plotting
        "seaborn>=0.12.2",    # plotting
        "torch>=1.13.1",      # GPDC torch version
        "gpytorch>=1.9.1",    # GPDC gpytorch version
        "ortools>=9.2",       # RPCMCI
    ]
}

# Graphical user interface (tigramite-gui). Optional: a plain
# `pip install tigramite` does not install these.
EXTRAS_REQUIRE["gui"] = ["streamlit>=1.55", "matplotlib>=3.7.0",
                         "scikit-learn>=1.2", "pandas", "seaborn>=0.12.2"]

# Define the packages needed for testing
TESTS_REQUIRE = ["pytest", "scikit-learn>=1.2",
                 "torch>=1.13.1", "gpytorch>=1.9.1"]
EXTRAS_REQUIRE["test"] = TESTS_REQUIRE
# Define the extras needed for development
EXTRAS_REQUIRE["dev"] = EXTRAS_REQUIRE["all"]

# Run the setup
setup(
    name="tigramite",
    version="6.0.0.0",
    packages=["tigramite", "tigramite.independence_tests", "tigramite.toymodels",
              "tigramite.further_methods", "tigramite.gldf", "tigramite.gldf.bridges",
              "tigramite.gui"],
    entry_points={"console_scripts": ["tigramite-gui = tigramite.gui.__main__:main"]},
    license_expression="GPL-3.0-or-later",
    license_files=["license.txt"],
    description="Tigramite causal inference for time series",
    author="Jakob Runge",
    author_email="jakob@jakob-runge.com",
    url="https://github.com/jakobrunge/tigramite/",
    long_description=long_description,
    long_description_content_type="text/markdown",
    keywords="causal inference, causal discovery, prediction, time series",
    python_requires=">=3.10",
    install_requires=INSTALL_REQUIRES,
    extras_require=EXTRAS_REQUIRE,
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
)

