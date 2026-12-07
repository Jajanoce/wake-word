# Cache environment for the wake-word worker: source this before any uv command.
#   source env.sh
# Every cache stays on the project SSD; nothing is written to ~/.local/share,
# ~/.cache or /tmp. Paths are the owner-approved project cache.
#
# The cache roots are derived from this file's own directory, so the checkout can
# live anywhere; WAKE_CACHE_ROOT and WAKE_TMP_DIR override them. This file's
# directory is resolved whether it is sourced from bash (BASH_SOURCE) or from zsh
# (`%x`); both shell-specific forms stay inside quoted strings, so a POSIX
# `sh -n` still parses the file.
if [ -n "${BASH_VERSION:-}" ]; then
  eval '_wake_src="${BASH_SOURCE[0]}"'
elif [ -n "${ZSH_VERSION:-}" ]; then
  eval '_wake_src="${(%):-%x}"'
else
  _wake_src="$0"
fi
_wake_dir=$(cd -- "$(dirname -- "$_wake_src")" 2>/dev/null && pwd) || _wake_dir="$PWD"
: "${WAKE_CACHE_ROOT:=${_wake_dir}/.build-cache/wake}"
: "${WAKE_TMP_DIR:=${_wake_dir}/.build-cache/tmp}"
export WAKE_CACHE_ROOT WAKE_TMP_DIR
export UV_PYTHON_INSTALL_DIR="${WAKE_CACHE_ROOT}/python"
export UV_CACHE_DIR="${WAKE_CACHE_ROOT}/uv-cache"
export TMPDIR="${WAKE_TMP_DIR}"
export HF_HOME="${WAKE_CACHE_ROOT}/hf"
unset _wake_src _wake_dir
unset UV_PROJECT_ENVIRONMENT
