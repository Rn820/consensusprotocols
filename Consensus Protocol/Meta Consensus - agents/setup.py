"""
Setup script for Meta Consensus Protocol library
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="meta-consensus",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Meta consensus protocol that combines Component Consensus and LLM Agent Consensus",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/meta-consensus",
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
        # Depends on component Consensus and component LLM Consensus
    ],
    extras_require={
        "all": [
            "openai>=1.0.0",
            "anthropic>=0.18.0",
            "torch>=2.0.0",
        ],
    },
)

