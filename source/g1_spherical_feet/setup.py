"""Installation script for the local g1_spherical_feet Isaac Lab extension."""

from pathlib import Path

import toml
from setuptools import find_packages, setup

EXTENSION_PATH = Path(__file__).resolve().parent
EXTENSION_TOML_DATA = toml.load(EXTENSION_PATH / "config" / "extension.toml")

setup(
    name="g1_spherical_feet",
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[],
    include_package_data=True,
    zip_safe=False,
)
