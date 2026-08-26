#!/usr/bin/env bash
# One-shot setup for a fresh machine.
set -euo pipefail

cd "$(dirname "$0")"

python3 -m venv .venv
./.venv/bin/pip install --upgrade pip >/dev/null
./.venv/bin/pip install -e ".[dev]"

[ -f .env ] || cp .env.example .env
mkdir -p inbox output

echo
echo "Installed. Next:"
echo "  1. Put your key in .env:        ANTHROPIC_API_KEY=sk-ant-..."
echo "  2. Check the setup:             ./.venv/bin/ta doctor"
echo "  3. Try it offline:              ./.venv/bin/ta study tests/fixtures/sample_book.pdf --dry-run"
echo "  4. Build something real:        ./.venv/bin/ta study path/to/book.pdf --goal 'what you want out of it'"
echo "  5. Run it continuously:         ./.venv/bin/ta watch"
