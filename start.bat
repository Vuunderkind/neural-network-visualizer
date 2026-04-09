@echo off
chcp 65001 >nul
title AI Platform — Запуск
color 0A

echo.
echo  ╔════════════════════════════════════════╗
echo  ║         AI PLATFORM — ЗАПУСК          ║
echo  ╚════════════════════════════════════════╝
echo.

:: ── Ищем Python ──────────────────────────────────────────────
where python >nul 2>&1
if %errorlevel% == 0 (
    set PYTHON=python
    goto :found_python
)

where python3 >nul 2>&1
if %errorlevel% == 0 (
    set PYTHON=python3
    goto :found_python
)

:: Ищем по стандартному пути
if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe" (
    set PYTHON="C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe"
    goto :found_python
)
if exist "C:\Users\%USERNAME%\AppData\Local\Python\pythoncore-3.14-64\python.exe" (
    set PYTHON="C:\Users\%USERNAME%\AppData\Local\Python\pythoncore-3.14-64\python.exe"
    goto :found_python
)

echo  [ОШИБКА] Python не найден!
echo.
echo  Скачай Python 3.10+ с: https://python.org/downloads
echo  При установке поставь галочку "Add Python to PATH"
echo.
pause
exit /b 1

:found_python
echo  [OK] Python найден: %PYTHON%
echo.

:: ── Устанавливаем зависимости ─────────────────────────────────
echo  [1/3] Проверка и установка зависимостей...
%PYTHON% -m pip install flask flask-cors numpy werkzeug --quiet --no-warn-script-location
if %errorlevel% neq 0 (
    echo  [ПРЕДУПРЕЖДЕНИЕ] Проблема с pip, пробую без --quiet...
    %PYTHON% -m pip install flask flask-cors numpy werkzeug
)
echo  [OK] Зависимости установлены
echo.

:: ── Запускаем сервер ─────────────────────────────────────────
echo  [2/3] Запуск сервера на порту 5000...
echo.
echo  ════════════════════════════════════════
echo   Открой в браузере: http://localhost:5000
echo   Для остановки: закрой это окно
echo  ════════════════════════════════════════
echo.

:: Открываем браузер через 2 секунды
ping -n 3 127.0.0.1 >nul
start "" "http://localhost:5000"

:: Запускаем сервер
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
%PYTHON% server.py

echo.
echo  Сервер остановлен.
pause
