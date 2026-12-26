@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "UV_PYTHON_INSTALL_DIR=%CD%\.tools\python"
set UV_NATIVE_TLS=true
set UV_HTTP_TIMEOUT=300
set UV_LINK_MODE=copy
set UV_NO_CONFIG=1
if not exist .tools mkdir .tools
if exist .tools\uv.exe goto env
curl.exe -fL --retry 3 https://files.pythonhosted.org/packages/11/0b/50e13ebc1eedb36d88524b7740f78351be33213073e3faf81ac8925d0c6e/uv-0.9.18-py3-none-win_amd64.whl -o .tools\uv.zip || goto fail
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; if (([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes((Resolve-Path .tools\uv.zip).Path)))).Replace('-','') -ne 'c82b0e2e36b33e2146fba5f0ae6906b9679b3b5fe6a712e5d624e45e441e58e9'){throw 'Checksum error'}; Add-Type -AssemblyName System.IO.Compression.FileSystem; $z=[IO.Compression.ZipFile]::OpenRead((Resolve-Path .tools\uv.zip).Path); $e=$z.Entries | Where-Object Name -eq 'uv.exe'; [IO.Compression.ZipFileExtensions]::ExtractToFile($e,(Join-Path $PWD '.tools\uv.exe'),$true); $z.Dispose()" || goto fail
:env
if exist .venv\Scripts\python.exe goto deps
.tools\uv.exe venv --python 3.12 .venv || goto fail
:deps
set HF_HUB_DISABLE_XET=1
set HF_HUB_DOWNLOAD_TIMEOUT=180
.tools\uv.exe pip install --python .venv\Scripts\python.exe --index https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128 torchvision==0.23.0+cu128 || goto fail
.tools\uv.exe pip install --python .venv\Scripts\python.exe -r requirements-win.txt || goto fail
.venv\Scripts\python.exe -X utf8 setup_models.py || goto fail
.venv\Scripts\python.exe -X utf8 launch.py --check || goto fail
echo Installation OK
pause
exit /b 0
:fail
echo Installation failed. Check the error above and retry.
pause
exit /b 1
