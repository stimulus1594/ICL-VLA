"""ici_rr diagnostic: the EGL devices robosuite enumerates (mujoco.egl.egl_ext.eglQueryDevicesEXT, the list that
MUJOCO_EGL_DEVICE_ID indexes in robosuite's egl_context) and, per device, its DRM device file and the PCI address
behind it. Client environment (env_client.sh).
  python scripts/rr_egl_devices.py
"""
import ctypes, json, os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
from mujoco.egl import egl_ext as EGL
EGL_DRM_DEVICE_FILE_EXT = 0x3233
devs = EGL.eglQueryDevicesEXT()
lib = ctypes.CDLL("libEGL.so.1")
get = lib.eglGetProcAddress
get.restype = ctypes.c_void_p
get.argtypes = [ctypes.c_char_p]
q = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(get(b"eglQueryDeviceStringEXT"))
out = []
for i, d in enumerate(devs):
    ptr = ctypes.cast(d, ctypes.c_void_p).value if not isinstance(d, int) else d
    s = q(ptr, EGL_DRM_DEVICE_FILE_EXT)
    f = s.decode() if s else None
    pci = os.path.basename(os.path.realpath(f"/sys/class/drm/{os.path.basename(f)}/device")) if f else None
    out.append({"egl_index": i, "drm_file": f, "pci": pci})
print(json.dumps({"cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "n_devices": len(devs), "devices": out}))
