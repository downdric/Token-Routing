#!/usr/bin/env bash
set -euo pipefail
python setup.py build_ext --inplace
pip install .
