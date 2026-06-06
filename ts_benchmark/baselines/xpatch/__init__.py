__all__ = ["xPatch", "xPatch_SRS"]


def __getattr__(name):
    if name == "xPatch":
        from ts_benchmark.baselines.xpatch.xpatch import xPatch

        return xPatch
    if name == "xPatch_SRS":
        from ts_benchmark.baselines.xpatch.xpatch_srs import xPatch_SRS

        return xPatch_SRS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
