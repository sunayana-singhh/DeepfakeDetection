"""
Setup script for Deepfake Detection System
==========================================

Installation script for the deepfake detection package.
"""

from setuptools import setup, find_packages
import os

# Read README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

# Package information
setup(
    name="deepfake-detection",
    version="1.0.0",
    author="Deepfake Detection Team",
    author_email="team@deepfake-detection.com",
    description="A comprehensive AI/ML system for detecting deepfake content in images and videos",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/deepfake-detection",
    project_urls={
        "Bug Tracker": "https://github.com/your-username/deepfake-detection/issues",
        "Documentation": "https://deepfake-detection.readthedocs.io/",
        "Source Code": "https://github.com/your-username/deepfake-detection",
    },
    packages=find_packages(include=["src", "src.*", "web_app", "web_app.*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Multimedia :: Video",
        "Topic :: Security",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.4.0",
            "isort>=5.12.0",
        ],
        "docs": [
            "sphinx>=7.0.0",
            "sphinx-rtd-theme>=1.3.0",
            "myst-parser>=2.0.0",
        ],
        "web": [
            "Flask>=2.3.0",
            "Flask-Uploads>=0.2.1",
            "gunicorn>=21.0.0",
        ],
        "blockchain": [
            "web3>=6.8.0",
            "eth-hash>=0.5.0",
        ],
        "optimization": [
            "onnx>=1.14.0",
            "onnxruntime>=1.15.0",
            "torch-pruning>=1.2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "deepfake-detect=src.cli.main:main",
            "deepfake-train=src.cli.train:main",
            "deepfake-evaluate=src.cli.evaluate:main",
            "deepfake-web=web_app.app:main",
        ],
    },
    include_package_data=True,
    package_data={
        "src": ["configs/*.yaml", "configs/*.json"],
        "web_app": ["templates/*.html", "static/*"],
    },
    zip_safe=False,
    keywords=[
        "deepfake",
        "detection",
        "ai",
        "machine-learning",
        "computer-vision",
        "neural-networks",
        "pytorch",
        "flask",
        "web-app",
    ],
)





