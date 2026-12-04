"""D-W2 engine bench: synthetic corpus, measurement runner and report (S5/T6).

The corpus is deterministic, generated locally with the one Piper Spanish voice
the tests already use, and cached under the project cache. The runner measures
each engine configuration the legacy lab compared (KWS on CPU, Whisper base and
small on CPU int8 and on CUDA float16) both as an isolated detector and through
the real `VadListener` pipeline, and writes raw JSON. `report` renders the table
that `wake_worker/RESULTS.md` documents.

Nothing here runs a microphone, and every path it writes lives under
`<project>/.build-cache/wake/`; `resolve_dir` refuses anything else.
"""
