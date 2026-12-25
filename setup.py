from pathlib import Path
import shutil
import urllib.request
import onnxruntime

target = Path("build/include")
target.mkdir(parents=True, exist_ok=True)
base = "https://raw.githubusercontent.com/"
sources = {
    "nmslib/hnswlib/v0.8.0/hnswlib/": [
        "hnswlib.h", "space_ip.h", "space_l2.h", "bruteforce.h",
        "visited_list_pool.h", "hnswalg.h", "stop_condition.h"
    ],
    "microsoft/onnxruntime/v1.24.4/include/onnxruntime/core/session/": [
        "onnxruntime_c_api.h", "onnxruntime_cxx_api.h", "onnxruntime_cxx_inline.h",
        "onnxruntime_float16.h", "onnxruntime_ep_c_api.h"
    ]
}

for folder, names in sources.items():
    for name in names:
        if not (target / name).exists():
            print(name, flush=True)
            urllib.request.urlretrieve(base + folder + name, target / name)

dll = Path(onnxruntime.__file__).parent / "capi/onnxruntime.dll"
shutil.copy(dll, "build")
