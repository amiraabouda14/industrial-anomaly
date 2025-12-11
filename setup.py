"""
Setup configuration for Industrial Anomaly Detection package
"""

from setuptools import setup, find_packages

with open('README.md', 'r', encoding='utf-8') as fh:
    long_description = fh.read()

setup(
    name='industrial-anomaly-detection',
    version='0.1.0',
    author='Amira',
    description='Time-series analysis framework for detecting machine faults from heterogeneous sensor data',
    long_description=long_description,
    long_description_content_type='text/markdown',
    packages=find_packages(),
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
    python_requires='>=3.8',
    install_requires=[
        'numpy>=1.21.0',
        'pandas>=1.3.0',
        'scipy>=1.7.0',
        'tensorflow>=2.8.0',
        'scikit-learn>=1.0.0',
        'matplotlib>=3.4.0',
        'seaborn>=0.11.0',
        'shap>=0.41.0',
        'pyyaml>=5.4.0',
        'tqdm>=4.62.0',
    ],
    extras_require={
        'dev': [
            'pytest>=6.2.0',
            'pytest-cov>=2.12.0',
            'black>=21.9b0',
            'flake8>=3.9.0',
        ],
        'notebook': [
            'jupyter>=1.0.0',
            'jupyterlab>=3.0.0',
            'ipywidgets>=7.6.0',
        ],
    },
)
