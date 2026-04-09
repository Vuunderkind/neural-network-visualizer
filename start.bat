@echo off
chcp 65001 >nul
title Нейронная Сеть — ИИ Визуализатор
echo.
echo  ========================================
echo   НЕЙРОННАЯ СЕТЬ — ЗАПУСК СЕРВЕРА
echo  ========================================
echo.
echo  Открой браузер: http://localhost:5000
echo.
set PYTHONIOENCODING=utf-8
"C:\Users\NOXQD\AppData\Local\Python\pythoncore-3.14-64\python.exe" server.py
pause
