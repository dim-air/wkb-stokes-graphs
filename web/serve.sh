#!/usr/bin/env bash
# Local preview of the gray-line map: assembles _site/ exactly as the pages workflow does and serves it.
#   bash web/serve.sh          -> http://localhost:8000/
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site && mkdir -p _site/py _site/data
cp web/index.html web/app.js web/worker.js _site/
cp web/data/*.json _site/data/
cp wkb/stokes_wkb.py wkb/wkb_expr.py wkb/boutroux.py web/web_api.py _site/py/
(cd skills && zip -qr -X ../_site/exact-wkb.zip exact-wkb)
cd _site && exec python3 -m http.server "${1:-8000}"
