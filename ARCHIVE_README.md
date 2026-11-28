# Packaged lane detection project

Snapshot: 27 November 2026. Extract this ZIP before running commands.

## Install dependencies using uv

Run inside the extracted `lane-detector` folder. Python 3.12 matches the tested environment.
The virtual environment and installed libraries are intentionally excluded; install them locally.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt
uv pip install --python .venv/Scripts/python.exe --no-deps -e .
```

## Model files

Both official pretrained model files and their SHA-256 sidecars are included.

## Start the app

```powershell
.venv/Scripts/python.exe -m streamlit run app.py
```

See `README.md` for CLI commands and `project_documentation/README.md` for all PDF and Markdown guides.
Optional documentation-generation dependencies are listed in `project_documentation/tools/requirements-docs.txt`.

## Archive contents and exclusions

Includes application source, tests, configuration, dependency declarations and lock file,
model download script, third-party notices, all documentation, figures, and validation records.
Two small example summary JSON files are retained so the documentation's evidence links resolve.
The original generated media and other bulk processing outputs are omitted.

Excludes Git metadata and helper files, installed libraries and virtual environments,
package/build/editor caches, bytecode, temporary files, local secrets, and other ZIP archives.
`ARCHIVE_MANIFEST.json` lists every packaged source file and its SHA-256 digest.
