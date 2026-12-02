#!/usr/bin/env bash
# Regenerate Axiomorph compatibility icons from the canonical SVG.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "$ROOT/packaging/nightly-icons.py" "$@"
