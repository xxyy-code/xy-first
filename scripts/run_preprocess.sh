#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

SRC_PATH="${SRC_PATH:-/path/to/raw_data}"
TAR_PATH="${TAR_PATH:-/path/to/processed_data}"

python preprocess.py --src_path "${SRC_PATH}" --tar_path "${TAR_PATH}"
