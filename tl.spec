from PyInstaller.utils.hooks import collect_data_files

keep = ("PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx")
datas = [d for d in collect_data_files("rapidocr") if not d[0].endswith(".onnx") or d[0].endswith(keep)]
datas += collect_data_files("langdetect")
datas += [("icon.png", ".")]

a = Analysis(
    ["tl.py"],
    datas=datas,
    excludes=["matplotlib", "scipy", "pandas", "IPython", "pytest", "torch", "paddle", "openvino", "tensorrt", "mnn"],
)
import os
sysdir = os.path.join(os.environ["SystemRoot"], "System32")
bins = []
for b in a.binaries:
    if "opencv_videoio_ffmpeg" in b[0]:
        continue
    n = b[0].lower()
    if n.startswith(("msvcp140", "vcruntime140", "concrt140")) and os.path.exists(os.path.join(sysdir, b[0])):
        b = (b[0], os.path.join(sysdir, b[0]), b[2])
    bins.append(b)
a.binaries = bins
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="translator",
    icon="icon.ico",
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="5RT")
