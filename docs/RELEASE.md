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
- Por defecto, sin `--models-dir`, el binario compilado guarda en una carpeta fija fuera de la release:
  `$XDG_DATA_HOME/modora-wake-word/models` si `XDG_DATA_HOME` es una ruta absoluta no vacía, o
  `~/.local/share/modora-wake-word/models` con un `HOME` absoluto y no vacío. Esa carpeta no depende de
  la versión del binario: se conserva entre actualizaciones.
- Precedencia del binario compilado: `--models-dir` > `WAKE_MODELS_DIR` > carpeta fija del usuario.
  `WAKE_CACHE_ROOT` y `HF_HOME` no redirigen los modelos del binario compilado.
- `--models-dir <ruta>` es opcional y es la carpeta base de modelos, con el mismo significado que el ajuste
  `models_dir` del mod: puede ser absoluta o relativa al directorio actual, y los modelos quedan en
  `<ruta>/<modelo>/...`. Sin `--models-dir`, `WAKE_MODELS_DIR`, `XDG_DATA_HOME` ni `HOME` válidos, falla
  limpiamente por stderr pidiendo `--models-dir`, con código `2`, stdout vacío y sin escribir nada.
- El subcomando imprime en stdout la ruta final absoluta de la carpeta base como `Models base
  (models_dir): <ruta>`; apunta `models_dir` en Modora a esa misma carpeta. Los modelos quedan en
  `<base>/<modelo>/...`.
- La descarga reutiliza los pines de `src/wake_worker/models.py`, verifica tamaño y SHA-256 y nunca
  sobrescribe un archivo existente que no coincida.
- `./wake-worker --help` y `./wake-worker fetch-models --help` muestran la ayuda. Información a stdout,
  errores a stderr; códigos: `0` éxito, `2` uso incorrecto, `1` descarga/verificación fallida. Sin
  argumentos sigue siendo el worker del seam (un subcomando desconocido falla por stderr, stdout vacío).

Desde el repositorio (desarrollo), el CLI de un solo modelo sigue igual y escribe el progreso en stderr;
conserva `.build-cache/wake/models` del repositorio y respeta `WAKE_MODELS_DIR`/`HF_HOME`/`WAKE_CACHE_ROOT`:
```sh
source env.sh
uv run python -m wake_worker.fetch_models whisper-small  # también: whisper-base, kws
```
Configura `models_dir` en Modora con una ruta absoluta; el worker nunca descarga modelos.

## Actualizar una instalación existente

Por defecto los modelos viven fuera de la release, en `~/.local/share/modora-wake-word/models` (o
`$XDG_DATA_HOME/modora-wake-word/models`), así que `--models-dir` ya no hace falta para conservarlos:
```sh
./wake-worker fetch-models whisper-small                # imprime la carpeta base fija
```
- Para actualizar, inspecciona, aprueba y actualiza el nuevo paquete desde Modora (`mod.json` +
  `wake-worker`); no edites a mano el almacén de paquetes del host. Luego apunta `models_dir` en Modora a
  esa misma carpeta fija (la ruta absoluta que imprime `fetch-models`); los modelos se conservan y no hace
  falta volver a descargarlos.
- Si vuelves a ejecutar `./wake-worker fetch-models <modelos>` sobre esa carpeta fija, los modelos ya
  verificados quedan intactos y solo se descargan los archivos nuevos o faltantes. Un archivo local que
  no coincide no se sobrescribe: quítalo a mano y reintenta.
- Si con una versión anterior descargaste modelos junto al ejecutable
  (`<directorio de wake-worker>/.build-cache/wake/models`), muévelos a la carpeta fija
  (`~/.local/share/modora-wake-word/models` o `$XDG_DATA_HOME/modora-wake-word/models`) o vuelve a
  ejecutar `./wake-worker fetch-models <modelos>` para descargarlos en esa carpeta fija; luego apunta
  `models_dir` en Modora allí. Ese destino junto al ejecutable ya no se usa.
- `--models-dir /ruta/absoluta-fija/models` sigue disponible si prefieres otra carpeta fija; usa la misma
  ruta en Modora y en el comando.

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
