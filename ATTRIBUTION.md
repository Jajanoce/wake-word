# Attribution

## Code copied from the owner's legacy project

Code reused from `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/` (the owner's project,
AGPL-3.0, with no per-file license headers) is listed here with its source path and
line ranges. That checkout is read-only: nothing of it is modified or executed there.

| Legacy source (path:lines) | Copied into | Notes |
|---|---|---|
| _none yet_ | | T1 (scaffold + protocol) copies no legacy code. |

## Third-party models and weights

No third-party model or weight is committed to this repository. Models stay in the
untracked HF cache (`HF_HOME` inside the project `.build-cache`) and are fetched only
with the owner's approval.

## Planned third-party components

Each row reads "to be confirmed when added": the license is confirmed against the
installed package metadata or the model card before the dependency or model lands.

| Component | Role | License | Status |
|---|---|---|---|
| faster-whisper | ASR engine | MIT | planned, to be confirmed when added |
| ctranslate2 | inference runtime under faster-whisper | MIT | planned, to be confirmed when added |
| onnxruntime | ONNX inference runtime | MIT | planned, to be confirmed when added |
| sherpa-onnx | streaming KWS runtime | Apache-2.0 | planned, to be confirmed when added |
| KWS weights `jguerrisi/sherpa-onnx-kws-zipformer-es-3M-2026-08-08` | Spanish streaming KWS model | Apache-2.0 | planned; carries its dataset and Piper-voice attribution; **no redistribution** (downloaded locally, never committed) |
| `Systran/faster-whisper-base` | ASR weights | MIT | planned; local cache only |
| `Systran/faster-whisper-small` | ASR weights | MIT | planned; local cache only |
| Piper voice `es_MX-claude-high` | synthetic speech for the bench corpus | to be confirmed when added | planned; local file only, never committed |
