# Release de Wake Word (Linux x86_64)

La versión estable es `0.1.0`: debe coincidir en `pyproject.toml`, el manifiesto del paquete y el tag `v0.1.0`.

## Requisitos
- Linux x86_64 con glibc ≥ 2.28, `libstdc++` y PortAudio.
- `uv` y Python 3.12 administrado por `uv`; se usan `uv.lock` y `release-build-requirements.txt`.

## Construcción local
```sh
source env.sh
uv run python src/wake_worker/package/build_release.py
```
El builder escribe `.build-cache/wake/release/utsuwa.wake/` (`mod.json` y el binario ejecutable `wake-worker`)
y valida tamaño ≤ 256 MiB, SHA-256, ausencia de modelos/CUDA/bibliotecas del host, glibc y smoke test.
`mod.json` declara en `platforms[0].digest` el SHA-256 exacto de `wake-worker`.

## Importar en Modora
La release entrega un `.tar.gz` de transporte (`utsuwa.wake-<versión>-linux-x86_64.tar.gz` con
`utsuwa.wake/mod.json` y `wake-worker`) y `SHA256SUMS`. **Extráelo antes de importar**:
1. Descarga ambos y verifica con `sha256sum --check --strict SHA256SUMS`.
2. Extrae con `tar -xzf utsuwa.wake-0.1.0-linux-x86_64.tar.gz`.
3. En Modora elige como paquete local `utsuwa.wake/mod.json`, junto a `wake-worker`; el host exige
   un `mod.json` local, no el comprimido, y verifica el `digest` contra `wake-worker`.

## Modelos
Los modelos **no van en el paquete** y el worker nunca descarga modelos. Quien usa la release compilada
no necesita Python ni `uv`: descarga y verifica los modelos con el propio binario:
```sh
./wake-worker fetch-models whisper-small                # también: whisper-base, kws
./wake-worker fetch-models whisper-small kws --models-dir /ruta/absoluta/models
```
- Modelos soportados: `whisper-small`, `whisper-base` y `kws` (uno o varios).
- `--models-dir <ruta>` es la carpeta base de modelos, con el mismo significado que el ajuste `models_dir`
  del mod: puede ser absoluta o relativa al directorio actual, y los modelos quedan en `<ruta>/<modelo>/...`;
  después apunta `models_dir` en Modora a esa misma carpeta.
- Sin `--models-dir`, si no hay `WAKE_CACHE_ROOT` (ni `WAKE_MODELS_DIR`/`HF_HOME`), el binario usa
  `<directorio de wake-worker>/.build-cache/wake/models`; el modo fuente/desarrollo conserva
  `.build-cache/wake/models` del repositorio.
- La descarga reutiliza los pines de `src/wake_worker/models.py`, verifica tamaño y SHA-256 y nunca
  sobrescribe un archivo existente que no coincida.
- `./wake-worker --help` y `./wake-worker fetch-models --help` muestran la ayuda. Información a stdout,
  errores a stderr; códigos: `0` éxito, `2` uso incorrecto, `1` descarga/verificación fallida. Sin
  argumentos sigue siendo el worker del seam (un subcomando desconocido falla por stderr, stdout vacío).

Desde el repositorio (desarrollo), el CLI de un solo modelo sigue igual y escribe el progreso en stderr:
```sh
source env.sh
uv run python -m wake_worker.fetch_models whisper-small  # también: whisper-base, kws
```
Configura `models_dir` con una ruta absoluta; el worker nunca descarga modelos.

## Actualizar una instalación existente

Para conservar los modelos entre versiones, guárdalos en una carpeta fija fuera de la carpeta de la
release y usa la misma ruta absoluta en `--models-dir` y en el ajuste `models_dir` de Modora:
```sh
./wake-worker fetch-models whisper-small --models-dir /ruta/absoluta-fija/models
```
- Para actualizar, inspecciona, aprueba y actualiza el nuevo paquete desde Modora (`mod.json` +
  `wake-worker`); los modelos de esa carpeta fija se conservan y no hace falta volver a descargarlos.
  No edites a mano el almacén de paquetes del host.
- Si vuelves a ejecutar `./wake-worker fetch-models <modelos> --models-dir /ruta/absoluta-fija/models`
  sobre esa carpeta, los modelos ya verificados quedan intactos y solo se descargan los archivos nuevos
  o faltantes. Un archivo local que no coincide no se sobrescribe: quítalo a mano y reintenta.
- No uses el destino por defecto junto al ejecutable
  (`<directorio de wake-worker>/.build-cache/wake/models`) para conservar los modelos entre versiones:
  vive dentro de la carpeta de esa release.

## Publicar una release mediante tag
El workflow `.github/workflows/release.yml` se dispara solo al subir un tag `v*`: en un runner `ubuntu-24.04`
(Linux x86_64) fija `uv` 0.13.12 y Python 3.12.16, ejecuta `uv sync --frozen`, `pytest -q` y `build_release.py`,
valida la versión del manifiesto contra `pyproject.toml` y que `refs/tags/v<versión>^{commit}` coincida con
`HEAD`, y prepara el `.tar.gz` con `SHA256SUMS`. El job de publicación, aislado con `contents: write` y solo
`GITHUB_TOKEN`, revisa `SHA256SUMS` y ejecuta `gh release create "$TAG_NAME" ... --verify-tag --draft`:
`--verify-tag` no crea la release si el tag no existe y `--draft` la deja como **borrador** para revisión del
dueño. El workflow no crea tags ni publica la release. Con merge a `main` y push autorizados:
```sh
git tag v0.1.0
git push origin v0.1.0
```
