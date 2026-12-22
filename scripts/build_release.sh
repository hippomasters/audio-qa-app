#!/usr/bin/env bash
# Build the files of a release in dist/: the wheel with the web page, the tested package versions, the installers and checksums.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf dist audioqa/app/static

npm --prefix audioqa/app/web ci --no-audit --no-fund
npm --prefix audioqa/app/web run build
test -f audioqa/app/static/index.html

uv build --wheel --out-dir dist
# The CUDA libraries follow from the PyTorch build that fits the user's driver, so their versions stay open.
uv export --frozen --no-emit-project --no-hashes --no-annotate --no-header | grep -vE '^(nvidia-|cuda-)' > dist/constraints.txt
cp install.sh install.ps1 dist/
rm -f dist/.gitignore
(cd dist && sha256sum -- * > ../SHA256SUMS && mv ../SHA256SUMS .)
