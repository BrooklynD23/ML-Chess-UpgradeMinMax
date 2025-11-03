"""
Setup configuration for Chess ML Engine.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = ""
if readme_file.exists():
    long_description = readme_file.read_text(encoding="utf-8")

setup(
    name="chess-ml-engine",
    version="1.0.0",
    description="Machine Learning powered chess evaluation engine",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Chess ML Team",
    python_requires=">=3.8",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    include_package_data=True,
    install_requires=[
        "torch>=2.0.0",
        "python-chess>=1.9.4",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "fastapi>=0.104.0",
        "uvicorn[standard]>=0.24.0",
        "pydantic>=2.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "isort>=5.12.0",
        ],
        "training": [
            "tensorboard>=2.14.0",
            "tqdm>=4.66.0",
            "kaggle>=1.5.16",
        ],
        "notebook": [
            "ipywidgets>=8.1.0",
            "ipython>=8.12.0",
            "jupyter>=1.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "chess-ml-train=scripts.train_model:main",
            "chess-ml-api=src.api.app:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Games/Entertainment :: Board Games",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
