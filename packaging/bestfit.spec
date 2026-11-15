# PyInstaller build definition for the BestFit ML Platform desktop application.
# Build from the project root:  pyinstaller packaging/bestfit.spec --noconfirm
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parent  # noqa: F821  (SPECPATH is defined by PyInstaller)

datas = [
    (str(ROOT / "frontend"), "frontend"),
    (str(ROOT / ".streamlit"), ".streamlit"),
    (str(ROOT / "examples"), "examples"),
    (str(ROOT / "packaging" / "icon.ico"), "packaging"),
    (str(ROOT / "LICENSE"), "."),
]
binaries = []
hiddenimports = (
    collect_submodules("backend")
    + collect_submodules("automl")
    + collect_submodules("sklearn")
    + collect_submodules("uvicorn")
    + ["multipart", "python_multipart", "openpyxl", "httpx", "psutil", "sqlalchemy.dialects.sqlite"]
)
for package in ("streamlit", "plotly", "altair", "pyarrow", "pydeck"):
    try:
        d, b, h = collect_all(package)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as exc:  # optional packages
        print(f"skip {package}: {exc}")
for package in ("streamlit", "plotly", "pandas", "numpy", "scikit-learn", "fastapi", "uvicorn", "httpx", "pydantic"):
    datas += copy_metadata(package)

a = Analysis(  # noqa: F821
    [str(ROOT / "desktop" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["pytest", "IPython", "notebook", "matplotlib.tests", "sklearn.tests"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="BestFitML",
    console=False,
    icon=str(ROOT / "packaging" / "icon.ico"),
)
coll = COLLECT(exe, a.binaries, a.datas, name="BestFitML")  # noqa: F821
