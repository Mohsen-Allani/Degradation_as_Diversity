"""Pre-flight check for the full GPU run: reports anything missing.

Rebuilding the tables and figures needs none of this, only requirements-report.txt.

Checks the Python version, the required packages, duplicate OpenCV and
ONNXRuntime installations, GPU visibility for both torch and onnxruntime, the
MagFace weights, the datasets on disk, the split and the image cache.

    python scripts/verify_setup.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK, FAIL, WARN = "  OK  ", " FAIL ", " WARN "
problems = []


def _installed(md, dist):
    try:
        md.version(dist)
        return True
    except md.PackageNotFoundError:
        return False


def check(label, fn, fatal=True):
    try:
        status, detail = fn()
    except Exception as e:
        status, detail = False, f"{type(e).__name__}: {e}"
    tag = OK if status else (FAIL if fatal else WARN)
    print(f"[{tag}] {label:28s} {detail}")
    if not status and fatal:
        problems.append(label)
    return status


def main():
    print(f"root: {ROOT}\n")

    def py():
        v = sys.version_info
        return v >= (3, 11), f"Python {v.major}.{v.minor}.{v.micro}"

    def deps():
        missing = []
        for m in ("numpy", "pandas", "cv2", "matplotlib", "tqdm", "torch",
                  "onnxruntime", "insightface"):
            try:
                __import__(m)
            except ImportError:
                missing.append(m)
        return not missing, ("all present" if not missing else f"missing: {missing}")

    def opencv_dupe():
        import importlib.metadata as md
        found = [d for d in ("opencv-python", "opencv-python-headless",
                             "opencv-contrib-python")
                 if _installed(md, d)]
        return len(found) <= 1, (f"{found or 'none'}"
                                 + ("  <- install only ONE" if len(found) > 1 else ""))

    def ort_dupe():
        import importlib.metadata as md
        found = [d for d in ("onnxruntime", "onnxruntime-gpu")
                 if _installed(md, d)]
        return len(found) <= 1, (f"{found or 'none'}"
                                 + ("  <- install only ONE" if len(found) > 1 else ""))

    def gpu():
        import torch, onnxruntime as ort
        t = torch.cuda.is_available()
        o = "CUDAExecutionProvider" in ort.get_available_providers()
        name = torch.cuda.get_device_name(0) if t else "no CUDA device"
        return t and o, f"torch={t} onnxruntime={o} | {name}"

    def threads():
        from masface import _env, config
        return True, (f"{_env.NUM_THREADS} compute | {config.IO_WORKERS} io "
                      f"| prefetch {config.PREFETCH}")

    def weights():
        from masface import config
        p = config.MAGFACE_WEIGHTS
        if not p.exists():
            return False, f"missing: {p}"
        mb = p.stat().st_size / 1e6
        return mb > 100, f"{p.name} ({mb:.0f} MB)"

    def datasets():
        from masface import config
        rows = []
        ok = True
        for name, root, pat in (("Kinect", config.KINECT_ROOT, "*.bmp"),
                                ("LFFD", config.LFFD_ROOT, "*.bmp")):
            if not root.exists():
                rows.append(f"{name}: MISSING"); ok = False; continue
            n = sum(1 for _ in root.rglob(pat))
            rows.append(f"{name}: {n} bmp")
            if n == 0:
                ok = False
        return ok, " | ".join(rows)

    def split_build():
        from masface import config, data
        sp = data.build_dataset_split()
        g = (sp.role == "gallery").sum(); p = (sp.role == "probe").sum()
        return len(sp) > 0, (f"{config.DATASET}: {sp.identity.nunique()} ids, "
                             f"{g} gallery, {p} probes")

    def cache():
        from masface import config, data, imagecache
        man = imagecache.read_manifest()
        if man is None:
            return False, f"not built -> run scripts/build_cache.py ({config.CACHE_DIR})"
        sp = data.build_dataset_split()
        n = sp.path.nunique()
        msg = (f"{man['written']} cached, {man['in place']} already small "
               f"| max side {man['max_side']}px | built {man['built_at']}")
        stale = []
        if man["dataset"] != config.DATASET:
            stale.append(f"built for '{man['dataset']}', config says '{config.DATASET}'")
        if man["max_side"] != config.CACHE_MAX_SIDE:
            stale.append(f"CACHE_MAX_SIDE changed to {config.CACHE_MAX_SIDE}")
        if man["source_images"] != n:
            stale.append(f"{n} images now vs {man['source_images']} at build time")
        if stale:
            return False, msg + " | STALE: " + "; ".join(stale) + " -> rebuild"
        return True, msg

    check("python", py)
    check("packages", deps)
    check("single opencv install", opencv_dupe, fatal=False)
    check("single onnxruntime", ort_dupe, fatal=False)
    check("gpu", gpu, fatal=False)
    check("threads", threads, fatal=False)
    check("magface weights", weights)
    check("datasets on disk", datasets)
    check("split builds", split_build)
    check("image cache", cache, fatal=False)

    print()
    if problems:
        print("Tables and figures: only requirements-report.txt is needed.")
        print("Full GPU run: NOT READY. Fix:", ", ".join(problems))
        return 1
    print("READY for the full GPU run. Next: python scripts/build_cache.py --dataset lffd")
    return 0


if __name__ == "__main__":
    sys.exit(main())
