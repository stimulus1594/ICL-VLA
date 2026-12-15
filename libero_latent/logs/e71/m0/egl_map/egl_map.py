"""EGL device list as robosuite sees it (mujoco.egl.egl_ext.eglQueryDevicesEXT; robosuite renders on
all_devices[int(CUDA_VISIBLE_DEVICES)]) -> DRM device file of each device (EGL_EXT_device_drm) -> PCI bus -> nvidia-smi
index. Only queries the device list; creates no display or context."""
import ctypes, json, os, pathlib, subprocess
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
from mujoco.egl import egl_ext as EGL

devs = EGL.eglQueryDevicesEXT()
lib = ctypes.CDLL("libEGL.so.1")
get = lib.eglGetProcAddress
get.restype = ctypes.c_void_p
get.argtypes = [ctypes.c_char_p]
QS = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(get(b"eglQueryDeviceStringEXT"))
EGL_DRM_DEVICE_FILE_EXT = 0x3233
smi = {}
for line in subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"], capture_output=True,
                           text=True).stdout.splitlines():
    i, bus = [x.strip() for x in line.split(",")]
    smi[bus.lower()[-12:]] = int(i)
out = []
for k, d in enumerate(devs):
    ptr = ctypes.cast(d, ctypes.c_void_p).value if not isinstance(d, int) else d
    s = QS(ptr, EGL_DRM_DEVICE_FILE_EXT)
    f = s.decode() if s else None
    pci = None
    if f and f.startswith("/dev/dri/"):
        pci = os.path.basename(os.path.realpath(pathlib.Path("/sys/class/drm") / pathlib.Path(f).name / "device"))
    out.append({"egl_index": k, "drm": f, "pci": pci, "nvidia_smi_index": smi.get((pci or "").lower()[-12:])})
print(json.dumps({"egl_devices": len(devs), "map": out}))
