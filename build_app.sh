#!/bin/bash
# 猫狗识别程序 - 打包脚本 (Linux/Mac)

echo "========================================"
echo "猫狗识别程序 - 打包脚本"
echo "========================================"
echo ""

echo "正在检查PyInstaller..."
if ! python -c "import PyInstaller" 2>/dev/null; then
    echo "PyInstaller未安装，正在安装..."
    pip install pyinstaller
fi

echo ""
echo "正在打包程序..."
echo ""

pyinstaller --clean build_app.spec

if [ $? -ne 0 ]; then
    echo ""
    echo "打包失败！"
    exit 1
fi

echo ""
echo "========================================"
echo "打包完成！"
echo "========================================"
echo ""
echo "可执行文件位置: dist/猫狗识别程序"
echo ""
echo "注意："
echo "1. 请将模型文件 best_model.pth 放在可执行文件同目录下"
echo "2. 或者放在 checkpoints/best_model.pth"
echo ""

