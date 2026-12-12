# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_data_files, collect_submodules


hiddenimports = []
hiddenimports += collect_submodules("anvil_code")
hiddenimports += collect_submodules("textual")
hiddenimports += collect_submodules("rich")

datas = []
datas += collect_data_files("textual")
datas += collect_data_files("rich")
# Run by a separate Python that has ragas installed, so it has to exist as a file.
datas += [("anvil_code/qa_eval/ragas_bridge.py", "anvil_code/qa_eval")]
datas += [("anvil_code/qa_eval/ragas_prompts_ko.json", "anvil_code/qa_eval")]
datas += [("anvil_code/qa_eval/manual_ko.md", "anvil_code/qa_eval")]


a = Analysis(
    ["assistant.py"],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    # UTF-8 mode: files and command output are read as UTF-8 on every system
    # (Windows would otherwise use the local code page).
    [("X utf8", None, "OPTION")],
    name="anvil",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
