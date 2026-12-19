"""Synthetic market panel generator: regime/GARCH parameters, the Panel container, provenance checks and generate().

Submodules:
    params       Calibrated generator parameters (edges, regimes, GARCH, stress/bear windows, tails).
    panel        The Panel container, its fingerprint and provenance validation, and data caveats.
    kernels      Small rolling/cross-sectional NumPy helpers used by the generator.
    generator    generate() and validate_panel().

Every name is re-exported here, so `from {this package} import X` works as before."""
import numpy as np
from dataclasses import dataclass, field
from .params import (  # noqa: F401
    BEAR_DRIFT,
    BEAR_END,
    BEAR_START,
    BEAR_VOL,
    BETA_RW,
    CHAIN_MULT,
    CHAIN_P,
    DELIST_P,
    EDGE,
    GARCH_A,
    GARCH_B,
    GARCH_NU,
    GARCH_SIG_CAP,
    GARCH_Z_CAP,
    GJR_G,
    LAST_PANIC_RATE,
    MICRO_K,
    MOM_CALM,
    MOM_PANIC,
    MU_M,
    PANIC_DD,
    PANIC_SMOOTH,
    PANIC_VR,
    REGIME,
    REV_CALM,
    REV_PANIC,
    SENT_JUMP_P,
    SENT_PHI,
    SIG_BAR,
    STRESS_DRIFT,
    STRESS_END,
    STRESS_START,
    STRESS_VOL,
    TAIL_NU,
)
from .panel import (  # noqa: F401
    NULL_CAVEAT,
    Panel,
    SYNTHETIC_CAVEAT,
    fingerprint_panel,
    validate_panel_provenance,
)
from .kernels import (  # noqa: F401
    _blackout_masks,
    _cs_z,
    _rank1d,
    _roll_mean,
    _roll_std,
)
from .generator import (  # noqa: F401
    generate,
    validate_panel,
)
