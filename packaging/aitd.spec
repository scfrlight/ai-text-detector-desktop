# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec: one-folder build (faster start than one-file with torch).
# Build:  pyinstaller packaging/aitd.spec --noconfirm   -> dist/ai-text-detector/ai-text-detector.exe
# Models are NOT bundled; they are downloaded on first run into %LOCALAPPDATA%\ai-text-detector-desktop\models.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parent

(ROOT / "aitd" / "weights").mkdir(exist_ok=True)  # may contain only README.md in a fresh checkout
datas = [(str(ROOT / "aitd" / "weights"), "aitd/weights")]
datas += collect_data_files("transformers", include_py_files=False)
datas += collect_data_files("lingua")
datas += collect_data_files("reportlab")
for pkg in ("transformers", "tokenizers", "huggingface_hub", "safetensors", "torch", "numpy", "tqdm", "regex",
            "requests", "packaging", "filelock", "pyyaml", "xgboost"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass
datas += collect_data_files("xgboost")

# collect_submodules() runs in an isolated process that cannot always import the project package,
# so the built-in plugins and local modules are listed explicitly.
hidden = [f"aitd.detectors.{n}" for n in ("base", "_common", "xlmr_classifier", "stylometry", "perplexity", "binoculars",
                                           "fast_detectgpt", "embedding")] + [
    "aitd.lm", "aitd.embeddings", "aitd.linear", "aitd.features.stylometry", "aitd.langdetect", "aitd.report",
    "aitd.history", "aitd.models_download", "aitd.ui.main_window", "reportlab.pdfbase.ttfonts",
    "transformers.models.qwen2", "transformers.models.bert", "transformers.models.xlm_roberta",
    "sklearn.utils._typedefs", "lingua",
]

a = Analysis([str(ROOT / "app.py")], pathex=[str(ROOT)], binaries=[], datas=datas, hiddenimports=hidden,
             hookspath=[], runtime_hooks=[], excludes=["matplotlib", "IPython", "tkinter", "pandas", "datasets",
                                                       "torchvision", "torchaudio", "tensorflow", "jax", "pyarrow", "nvidia", "triton"],
             noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ai-text-detector", console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="ai-text-detector")
