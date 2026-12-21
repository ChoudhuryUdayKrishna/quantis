#!/bin/sh
# Run from any directory. Activate an installed environment or prepare a user-local one.
set -eu
cd "$(dirname "$0")/.."
if [ -n "${VIRTUAL_ENV:-}" ]; then
    env_dir=$VIRTUAL_ENV
else
    env_dir="${HOME}/.venvs/quantis"
fi
if [ ! -x "$env_dir/bin/python" ]; then
    if command -v python3.12 >/dev/null 2>&1; then
        interpreter=python3.12
    elif [ -x "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12" ]; then
        interpreter="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
    else
        interpreter=python3
    fi
    "$interpreter" -c 'import sys; sys.exit(0 if sys.version_info >= (3,12) else "Python 3.12+ required")'
    "$interpreter" -m venv "$env_dir"
fi
if ! "$env_dir/bin/python" -c 'import quantis, streamlit' >/dev/null 2>&1; then
    "$env_dir/bin/python" -m pip install -e .
fi
exec "$env_dir/bin/python" -m streamlit run app/dashboard.py --server.address 127.0.0.1 "$@"
