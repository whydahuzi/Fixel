@echo off
chcp 65001 >nul
title Fixel 本地预览服务器
echo ============================================
echo   Fixel 项目主页 - 本地预览
echo   启动后请勿关闭本窗口
echo ============================================
cd /d "%~dp0"
start "" http://localhost:8000/index.html
python -m http.server 8000
pause
