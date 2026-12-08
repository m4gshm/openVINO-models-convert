@REM set EXPECTED_OPENVINO_DEV_NAME=openvino_genai_windows_2026.5.0.0.dev20261009_x86_64
set EXPECTED_OPENVINO_DEV_NAME=dist
if not defined OPENVINO_DEV_NAME (
    set "OPENVINO_DEV_NAME=%EXPECTED_OPENVINO_DEV_NAME%"
) else if "%OPENVINO_DEV_NAME%" NEQ "%EXPECTED_OPENVINO_DEV_NAME%" (
    set "OPENVINO_DEV_NAME=%EXPECTED_OPENVINO_DEV_NAME%"
)

@REM PYTHONPATH/INTEL_OPENVINO_DIR are intentionally not cleared: when the guard below skips setupvars
@REM on a rerun, they must keep the values the first call set, else python falls back to the venv openvino_genai
@REM Guard on PYTHONPATH, not OPENVINO_LIB_PATHS: agent.bat clears PYTHONPATH but leaves the lib paths,
@REM so a stale lib path would skip setupvars and the venv openvino_genai would shadow the dist one.
echo "%PYTHONPATH%" | "%SystemRoot%\System32\find.exe" /i "\bin\%OPENVINO_DEV_NAME%\\" >NUL || call .\bin\%OPENVINO_DEV_NAME%\setupvars.bat
echo OPENVINO_DEV_NAME: %OPENVINO_DEV_NAME%
@REM experiments: never clean the kernel cache (explicit --cache_cleanup_days in a script wins)
.venv\Scripts\python agent.py --cache_cleanup_days 0 %*
