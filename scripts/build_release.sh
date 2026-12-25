#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf dist audioqa/app/static

npm --prefix audioqa/app/web ci --no-audit --no-fund
npm --prefix audioqa/app/web run build
test -f audioqa/app/static/index.html
test -s audioqa/app/static/THIRD_PARTY_NOTICES.txt

uv build --wheel --out-dir dist
uv export --frozen --no-emit-project --no-hashes --no-annotate --no-header | grep -vE '^(nvidia-|cuda-)' > dist/constraints.txt
cp install.sh install.ps1 dist/
rm -f dist/.gitignore
(cd dist && sha256sum -- * > ../SHA256SUMS && mv ../SHA256SUMS .)
