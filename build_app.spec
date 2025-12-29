# -*- mode: python ; coding: utf-8 -*-
# PyInstaller配置文件 - 用于打包猫狗识别程序

block_cipher = None

a = Analysis(
    ['app.py'],  # 主程序入口
    pathex=[],
    binaries=[],
    datas=[
        # 如果有模型文件，可以在这里包含（建议放在同目录）
        # ('checkpoints/best_model.pth', 'checkpoints'),
    ],
    hiddenimports=[
        'torch',
        'torchvision',
        'PIL',
        'PIL._tkinter_finder',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='猫狗识别程序',  # 生成的exe文件名
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,  # 使用UPX压缩（可选）
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # 不显示控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,  # 可以指定图标文件 'icon.ico'
)

