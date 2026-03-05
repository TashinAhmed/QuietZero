"""
Setup script for QuietZero - Neural Architecture Search with Swarm Intelligence.
"""

from setuptools import setup, find_packages
import os

# Read the README for long description
readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
long_description = ""
if os.path.exists(readme_path):
    with open(readme_path, 'r', encoding='utf-8') as f:
        long_description = f.read()

# Read requirements
requirements_path = os.path.join(os.path.dirname(__file__), 'requirements.txt')
requirements = []
if os.path.exists(requirements_path):
    with open(requirements_path, 'r', encoding='utf-8') as f:
        requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name='quietzero',
    version='0.1.0',
    author='Tashin Ahmed',
    author_email='',
    description='Neural Architecture Search with Swarm Intelligence Algorithms',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/TashinAhmed/QuietZero',
    license='MIT',
    
    # Package discovery
    packages=find_packages(exclude=['tests', 'tests.*', 'examples', 'examples.*']),
    
    # Dependencies
    python_requires='>=3.9,<3.13',
    install_requires=[
        'pyyaml>=6.0',
        'numpy>=1.21.0,<2.0',
        'torch>=1.9.0',
    ],
    extras_require={
        'tensorboard': ['tensorboard'],
        'dev': [
            'pytest>=6.0',
            'pytest-cov',
            'black',
            'flake8',
            'mypy',
        ],
    },
    
    # Include package data
    include_package_data=True,
    
    # Classifiers for PyPI
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Topic :: Scientific/Engineering',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
    
    # Keywords for searchability
    keywords=[
        'neural architecture search',
        'nas',
        'swarm intelligence',
        'optimization',
        'deep learning',
        'machine learning',
        'ant colony optimization',
        'particle swarm optimization',
        'artificial bee colony',
        'pytorch',
    ],
    
    # Entry points for CLI (if needed in future)
    entry_points={
        'console_scripts': [
            # 'quietzero=quietzero.cli:main',
        ],
    },
)