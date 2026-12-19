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
El builder escribe `.build-cache/wake/release/modora.wake/` (`mod.json` y el binario ejecutable `wake-worker`)
y valida tamaño ≤ 256 MiB, SHA-256, ausencia de modelos/CUDA/bibliotecas del host, glibc y smoke test.
`mod.json` declara en `platforms[0].digest` el SHA-256 exacto de `wake-worker`.

## Importar en Modora
La release entrega un `.tar.gz` de transporte (`modora.wake-<versión>-linux-x86_64.tar.gz` con
`modora.wake/mod.json` y `wake-worker`) y `SHA256SUMS`. **Extráelo antes de importar**:
1. Descarga ambos y verifica con `sha256sum --check --strict SHA256SUMS`.
2. Extrae con `tar -xzf modora.wake-0.1.0-linux-x86_64.tar.gz`.
3. En Modora elige como paquete local `modora.wake/mod.json`, junto a `wake-worker`; el host exige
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
- Con `models_dir` por defecto (`models` o `""`), el worker verifica primero `<directorio de datos>/models`
  y, si el modelo falta o no verifica, cae a la carpeta fija del usuario (KWS y Whisper por separado).
  Bajo `env_clear()` la ruta automática es solo la estándar POSIX
  `~/.local/share/modora-wake-word/models` (por `HOME` o el home POSIX de `pwd`); si `fetch-models`
  usó un `XDG_DATA_HOME` personalizado o un override no visible, usa como `models_dir` la base impresa
  salvo que sea esa ruta estándar; un `XDG_DATA_HOME` presente en el entorno de lanzamiento sí se
  respeta.
- `--models-dir <ruta>` es opcional y es la carpeta base de modelos, con el mismo significado que el ajuste
  `models_dir` del mod: puede ser absoluta o relativa al directorio actual, y los modelos quedan en
  `<ruta>/<modelo>/...`. Un `models_dir` personalizado (incluida `./models`, distinta del literal
  `models`) usa solo esa ruta: nunca hace fallback a la carpeta fija del usuario. Sin `--models-dir`,
  `WAKE_MODELS_DIR`, `XDG_DATA_HOME` ni `HOME` válidos, falla limpiamente por stderr pidiendo
  `--models-dir`, con código `2`, stdout vacío y sin escribir nada.
- El subcomando imprime en stdout la ruta final absoluta de la carpeta base como `Models base
  (models_dir): <ruta>`. Los modelos quedan en `<base>/<modelo>/...`; si la base es personalizada (o
  vino de un override que el host no verá), usa esa ruta impresa como `models_dir` en Modora, salvo que
  coincida con la ruta estándar.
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
Para el paquete de desarrollo que usa esa caché del repositorio, configura `models_dir` en Modora con esa
ruta (personalizada); la release compilada con `fetch-models` en la ruta estándar POSIX no necesita
tocarlo. El worker nunca descarga modelos.

## Actualizar una instalación existente

Los modelos viven fuera de la release: en la ruta estándar POSIX
`~/.local/share/modora-wake-word/models`, o en `$XDG_DATA_HOME/modora-wake-word/models` si el fetch usa
un `XDG_DATA_HOME` absoluto no vacío; actualizar el paquete no los borra y `--models-dir` no hace falta
para conservarlos:
```sh
./wake-worker fetch-models whisper-small                # imprime la carpeta base
```
- Para actualizar, inspecciona, aprueba y actualiza el nuevo paquete desde Modora (`mod.json` +
  `wake-worker`); no edites a mano el almacén de paquetes del host. Con el ajuste por defecto, solo la
  ruta estándar POSIX `~/.local/share/modora-wake-word/models` se encuentra automáticamente, sin editar
  Settings; una base no estándar (por ejemplo un `XDG_DATA_HOME` personalizado visible solo en tu
  terminal, o un `--models-dir` personalizado) necesita `models_dir` con la base impresa.
- Si vuelves a ejecutar `./wake-worker fetch-models <modelos>` sobre esa carpeta, los modelos ya
  verificados quedan intactos y solo se descargan los archivos nuevos o faltantes. Un archivo local que
  no coincide no se sobrescribe: quítalo a mano y reintenta. Reaplicar fetch solo necesita `models_dir`
  si la base es no estándar; la ruta estándar POSIX sigue siendo automática.
- Si con una versión anterior descargaste modelos junto al ejecutable
  (`<directorio de wake-worker>/.build-cache/wake/models`), muévelos a la ruta estándar
  (`~/.local/share/modora-wake-word/models`) o vuelve a ejecutar `./wake-worker fetch-models <modelos>`
  en la base que prefieras; la ruta estándar POSIX se encuentra automáticamente sin editar Settings,
  mientras que una base no estándar (incluido un `XDG_DATA_HOME` personalizado) necesita su ruta impresa
  en `models_dir`. Ese destino junto al ejecutable ya no se usa.
- `--models-dir /ruta/absoluta-fija/models` sigue disponible si prefieres otra carpeta fija; usa la misma
  ruta en Modora y en el comando (una ruta personalizada no hace fallback).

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
