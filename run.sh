#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
app_python=".venv/bin/python"
if [ ! -x "$app_python" ]; then
  app_python="python3"
fi
if ! "$app_python" -c 'import flask, PIL, docx' >/dev/null 2>&1; then
  printf '%s\n' '缺少网站依赖，请先按 README.md 中的步骤安装 requirements.txt。' >&2
  exit 1
fi
exec "$app_python" app.py "$@"
