"""
Setup script for LLM Consensus Protocol library
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="llm-consensus",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Consensus protocol for voting on LLM responses using CPU/GPU compute units",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/consensus-protocol",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.8",
    install_requires=[
        # Core functionality works with standard library
        # Optional dependencies for GPU support:
        # torch>=2.0.0  # For PyTorch GPU support
        # tensorflow>=2.13.0  # For TensorFlow GPU support
    ],
    extras_require={
        "gpu": [
            "torch>=2.0.0",
            "tensorflow>=2.13.0",
        ],
    },
)

