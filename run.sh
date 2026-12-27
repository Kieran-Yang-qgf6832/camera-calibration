#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ "$(uname -s)" != Linux ]]; then
  echo "此启动脚本目前支持 Linux。" >&2
  exit 1
fi

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON="$ROOT_DIR/.venv/bin/python"
elif [[ -x "$ROOT_DIR/venv/bin/python" ]]; then
  PYTHON="$ROOT_DIR/venv/bin/python"
else
  PYTHON="$(command -v python3 || true)"
fi

if [[ -z "$PYTHON" ]]; then
  echo "未找到 python3。请先安装 Python 3.10 或更高版本。" >&2
  exit 1
fi
if ! "$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
  echo "需要 Python 3.10 或更高版本，当前解释器为：" >&2
  "$PYTHON" --version >&2
  exit 1
fi

if ! "$PYTHON" -c 'import cv2, numpy, matplotlib, PIL, PySide6' >/dev/null 2>&1; then
  echo "运行依赖未安装。请在项目目录执行：" >&2
  echo "  python3 -m venv .venv" >&2
  echo "  .venv/bin/python -m pip install -r requirements.txt" >&2
  exit 1
fi

if [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
  echo "未检测到图形桌面会话（DISPLAY/WAYLAND_DISPLAY）。请在 Linux 桌面终端运行。" >&2
  exit 1
fi

exec "$PYTHON" "$ROOT_DIR/ui/app.py" --config "$ROOT_DIR/calibration_config.json"
