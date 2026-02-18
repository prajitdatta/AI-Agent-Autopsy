from setuptools import setup, find_packages

setup(
    name="ai-agent-autopsy",
    version="1.0.0",
    description="Deterministic evaluation framework for LLM agents — 15 metrics, 8 agent archetypes, 14 tasks, zero external dependencies",
    author="Prajit Datta",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[],
    extras_require={"dev": ["pytest>=7.0"]},
)
