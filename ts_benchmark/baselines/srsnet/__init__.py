'''
* @author: EmpyreanMoon
*
* @create: 2025-02-25 14:39
*
* @description: 
'''
__all__ = [
    "SRSNet"
]


def __getattr__(name):
    if name == "SRSNet":
        from ts_benchmark.baselines.srsnet.srsnet import SRSNet

        return SRSNet
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
