__all__ = ["PatchMLP", "PatchMLP_SRS"]


def __getattr__(name):
    if name == "PatchMLP":
        from ts_benchmark.baselines.patchmlp.patchmlp import PatchMLP

        return PatchMLP
    if name == "PatchMLP_SRS":
        from ts_benchmark.baselines.patchmlp.patchmlp_srs import PatchMLP_SRS

        return PatchMLP_SRS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
