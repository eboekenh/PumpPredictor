"""Packaging configuration for the ``pumpitup`` machine learning package."""

from setuptools import find_packages,setup
from typing import List

# Marker for the editable install line in requirements.txt
EDITABLE_INSTALL = '-e .'

def get_requirements(file_path:str) -> List[str]:
    """Read the dependencies from *file_path*, skipping the editable install line."""

    with open(file_path) as file_obj:
        requirements = [line.strip() for line in file_obj if line.strip()]
    return [req for req in requirements if req != EDITABLE_INSTALL]


setup(
    name="pumpitup",
    version="0.1.0",
    description="Water pump status classification for the DrivenData Pump It Up challenge",
    author="Ecem Bökenheide",
    author_email="ecemboekenheide@gmail.com",
    license="MIT",
    python_requires=">=3.9",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=get_requirements("requirements.txt"),
)