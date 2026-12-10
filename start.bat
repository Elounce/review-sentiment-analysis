@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================================
echo   Проектирование высокоскоростной системы анализа тональности текстов
echo   для пакетной и потоковой обработки сообщений - Запуск проекта
echo ============================================================================
echo.

if /I "%~1"=="--reinstall" (
    if exist ".venv\.all_deps_ready" del /q ".venv\.all_deps_ready"
)

if exist ".venv\Scripts\streamlit.exe" (
    if exist ".venv\.all_deps_ready" (
        goto :run_app
    )
)

set "USE_UV=0"
where uv >nul 2>&1
if %ERRORLEVEL%==0 (
    echo Обнаружен пакетный менеджер uv.
    echo Выберите способ установки всех зависимостей:
    echo   [1] uv ^(быстрая установка^)
    echo   [2] pip ^(стандартный Python venv^)
    echo.
    choice /c 12 /n /m "Ваш выбор (1 или 2): "
    if errorlevel 2 (
        set "USE_UV=0"
    ) else (
        set "USE_UV=1"
    )
) else (
    echo uv не найден, будет использован стандартный python -m venv + pip.
)

echo.
if "%USE_UV%"=="1" goto :install_with_uv
goto :install_with_pip

:install_with_uv
if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Создаю виртуальное окружение .venv через uv...
    uv venv .venv --python 3.12
    if errorlevel 1 (
        echo Не удалось создать с --python 3.12, пробую системный Python через uv...
        uv venv .venv
        if errorlevel 1 goto :error_exit
    )
)

echo [2/2] Скачиваю и устанавливаю все зависимости ^(requirements + dev + pytchat^)...
uv pip install -r requirements.txt -r requirements-dev.txt pytchat --python ".venv\Scripts\python.exe"
if errorlevel 1 goto :error_exit
goto :mark_ready

:install_with_pip
set "SYS_PY="
where python >nul 2>&1
if %ERRORLEVEL%==0 set "SYS_PY=python"
if not defined SYS_PY (
    where py >nul 2>&1
    if %ERRORLEVEL%==0 set "SYS_PY=py -3"
)

if not exist ".venv\Scripts\python.exe" (
    if not defined SYS_PY (
        echo ОШИБКА: Python не найден в системе. Установите Python 3.10+ или uv.
        goto :error_exit
    )
    echo [1/2] Создаю виртуальное окружение .venv через %SYS_PY%...
    %SYS_PY% -m venv .venv
    if errorlevel 1 goto :error_exit
)

".venv\Scripts\python.exe" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo Устанавливаю pip в .venv...
    ".venv\Scripts\python.exe" -m ensurepip --upgrade
    if errorlevel 1 goto :error_exit
)

echo [2/2] Скачиваю и устанавливаю все зависимости ^(requirements + dev + pytchat^)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt -r requirements-dev.txt pytchat
if errorlevel 1 goto :error_exit

:mark_ready
echo ok> ".venv\.all_deps_ready"
echo.
echo Все зависимости успешно установлены!

:run_app
if not exist ".venv\Scripts\streamlit.exe" (
    echo ОШИБКА: Не найден .venv\Scripts\streamlit.exe. Запустите: start.bat --reinstall
    goto :error_exit
)
echo.
echo Запускаю веб-приложение Streamlit ^(http://localhost:8501^)...
echo Для остановки нажмите Ctrl+C в этом окне.
echo.
".venv\Scripts\streamlit.exe" run app/streamlit_app.py
if errorlevel 1 goto :error_exit
goto :eof

:error_exit
echo.
echo Произошла ошибка при подготовке или запуске проекта.
pause
exit /b 1
