#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python research.py --days 365
python research.py --days 30
