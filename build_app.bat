@echo off
chcp 65001 >nul
echo ========================================
echo 猫狗识别程序 - 打包脚本
echo ========================================
echo.

echo 正在检查PyInstaller...
python -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo PyInstaller未安装，正在安装...
    pip install pyinstaller
)

echo.
echo 正在打包程序...
echo.

pyinstaller --clean build_app.spec

if errorlevel 1 (
    echo.
    echo 打包失败！
    pause
    exit /b 1
)

echo.
echo ========================================
echo 打包完成！
echo ========================================
echo.
echo 可执行文件位置: dist\猫狗识别程序.exe
echo.
echo 注意：
echo 1. 请将模型文件 best_model.pth 放在exe同目录下
echo 2. 或者放在 checkpoints\best_model.pth
echo.
pause

