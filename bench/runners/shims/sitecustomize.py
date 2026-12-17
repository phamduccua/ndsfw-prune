# Compatibility only (no algorithmic change): restore numpy aliases removed in numpy>=1.24, used by ResRep's code.
try:
    import numpy as _np
    for _k, _v in (('int', int), ('float', float), ('bool', bool)):
        if not hasattr(_np, _k): setattr(_np, _k, _v)
except Exception:
    pass
