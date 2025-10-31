"""
setup.py - Package installation configuration
"""

from setuptools import setup, find_packages

setup(
    name='edge-thermal-rl',
    version='1.0.0',
    description='RL-based joint autoscaling and DVFS for edge servers under thermal constraints',
    author='Research Team',
    author_email='research@example.com',
    license='MIT',
    packages=find_packages(),
    install_requires=[
        'numpy>=1.24',
        'pandas>=2.0',
        'torch>=2.0',
        'gym>=0.26',
        'stable-baselines3>=2.1',
        'matplotlib>=3.7',
        'seaborn>=0.12',
        'pyyaml>=6.0',
    ],
    extras_require={
        'dev': ['jupyter', 'pytest', 'black', 'flake8'],
        'demo': ['streamlit>=1.28'],
    },
    python_requires='>=3.9',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
)
