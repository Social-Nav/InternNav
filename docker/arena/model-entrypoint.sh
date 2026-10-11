#!/usr/bin/env bash
# Use baked or preinstalled dependencies, loading model code from this checkout only.
set -euo pipefail
export PYTHONPATH=/workspace/InternNav
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python=/opt/internnav_venv/bin/python
[[ -x "$python" ]] || { echo "Missing model dependency environment: $python" >&2; exit 2; }
"$python" - <<'PY'
from pathlib import Path
import internnav

expected = Path('/workspace/InternNav/internnav/__init__.py').resolve()
actual = Path(internnav.__file__).resolve()
if actual != expected:
    raise RuntimeError(f'Model import must come from the mounted checkout: {actual} != {expected}')
print(f'InternNav model source: {actual}', flush=True)
PY
exec "$python" /workspace/InternNav/scripts/realworld/http_internvla_server.py "$@"
