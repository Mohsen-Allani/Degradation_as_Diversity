"""GPU lifetime management for notebook-to-notebook handover.

Each notebook puts MagFace (PyTorch) and SCRFD (ONNXRuntime) on the GPU, and a
Jupyter kernel holds its CUDA allocations until the process exits, so earlier
notebooks left running starve the newest one on a small GPU.

``release()`` frees the model weights, the PyTorch allocator blocks and the
ONNXRuntime arena. It cannot free the CUDA context itself (~250-400 MB per
process); only ending the kernel does, which is what ``finish(shutdown=True)``
is for.
"""

import gc


def gpu_report(label=""):
    """Device-wide free memory. Counts other kernels too, which is the point."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
        info = {
            "free (MB)": round(free / 1e6),
            "total (MB)": round(total / 1e6),
            "held by this kernel (MB)": round(torch.cuda.memory_reserved() / 1e6),
        }
        if label:
            print(f"{label}: " + "  ".join(f"{k} {v}" for k, v in info.items()))
        return info
    except Exception as e:                                   # CPU-only box, or no driver
        print("GPU report unavailable:", e)
        return None


def _drop_onnx(obj):
    """Close the ONNXRuntime sessions inside a Detector, releasing its GPU arena."""
    app = getattr(obj, "app", None)
    if app is None:
        return
    for model in list(getattr(app, "models", {}).values()):
        if getattr(model, "session", None) is not None:
            model.session = None
    app.models = {}
    obj.app = None


def _drop_torch(obj):
    """Move a torch model off the GPU and drop the reference."""
    model = getattr(obj, "model", None)
    if model is None:
        return
    try:
        model.cpu()
    except Exception:
        pass
    obj.model = None


def release(*objects, verbose=True):
    """Free everything the given Detector / MagFaceEmbedder objects hold.

    Pass the objects, then ``del`` the names in the same cell: this function can
    only drop its own references::

        runtime.release(detector, embedder)
        del detector, embedder
    """
    before = gpu_report()
    for obj in objects:
        if obj is None:
            continue
        _drop_onnx(obj)
        _drop_torch(obj)
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()
    after = gpu_report()
    if verbose and before and after:
        print(f"released {after['free (MB)'] - before['free (MB)']} MB  |  "
              f"{after['free (MB)']} of {after['total (MB)']} MB now free")
    return after


def finish(*objects, shutdown=True, verbose=True):
    """Release GPU memory and end this kernel, so the next notebook starts clean.

    Cell outputs are already written to the notebook by the time the kernel stops,
    so nothing you have run is lost. Jupyter will show the kernel as dead; that is
    the intended state — reconnect only if you want to re-run this notebook.
    """
    release(*objects, verbose=verbose)
    if not shutdown:
        if verbose:
            print("kernel left running — the CUDA context (~300 MB) is still held")
        return
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is None or not hasattr(ip, "kernel"):
            print("not inside a Jupyter kernel; nothing to shut down")
            return
        if verbose:
            print("shutting down this kernel — the next notebook now has the whole GPU")
        ip.kernel.do_shutdown(restart=False)
    except Exception as e:
        print("could not shut the kernel down automatically:", e)
        print("close it from the Jupyter 'Running' tab instead")
