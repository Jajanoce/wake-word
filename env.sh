# Cache environment for the wake-word worker: source this before any uv command.
#   source wake_worker/env.sh
# Every cache stays on the project SSD; nothing is written to ~/.local/share,
# ~/.cache or /tmp. Paths are the owner-approved project cache.
export UV_PYTHON_INSTALL_DIR=/mnt/Datos-2TB/AI/Tools/utsuwa-modded/.build-cache/wake/python
export UV_CACHE_DIR=/mnt/Datos-2TB/AI/Tools/utsuwa-modded/.build-cache/wake/uv-cache
export TMPDIR=/mnt/Datos-2TB/AI/Tools/utsuwa-modded/.build-cache/tmp
export HF_HOME=/mnt/Datos-2TB/AI/Tools/utsuwa-modded/.build-cache/wake/hf
unset UV_PROJECT_ENVIRONMENT
