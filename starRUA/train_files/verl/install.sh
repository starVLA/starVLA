#!/usr/bin/env bash
# Install the StarRUA build of verl into the active training environment.
# Arguments are passed to pip install (for example --no-deps in a prepared environment).
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
revision=8e03c039f9a70750490c93196b759b332fc029fd
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/src"
if [[ -n ${VERL_SOURCE:-} ]]; then
    source_repo=$VERL_SOURCE
else
    source_repo=$tmp/upstream
    git init --quiet "$source_repo"
    git -C "$source_repo" fetch --quiet --depth 1 https://github.com/volcengine/verl.git "$revision"
fi
git -C "$source_repo" archive "$revision" | tar -x -C "$tmp/src"
(cd "$tmp/src" && git apply "$dir/qwen35-sft.patch" && git apply "$dir/qwen4-compat.patch")
# Mark the installed distribution and retain attribution in the generated wheel.
printf '%s\n' '0.10.0.dev0+starrua.1' > "$tmp/src/verl/version/version"
cp "$dir/NOTICE" "$tmp/src/NOTICE"
python -m pip install "$@" "$tmp/src"
