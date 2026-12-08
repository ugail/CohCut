"""CohCut: structural compression of equivariant quantum neural networks
from the gradient-mode kernel.

The five modules are materialised verbatim from the paper notebook and use
flat imports, so this package prepends its own directory to sys.path and
re-exports the public API.
"""
import os as _os
import sys as _sys

_here = _os.path.dirname(_os.path.abspath(__file__))
if _here not in _sys.path:
    _sys.path.insert(0, _here)

import cohalign_core as core          # noqa: E402
import cohalign_rates as rates        # noqa: E402
import cohalign_bench as bench        # noqa: E402
import cohcut_kernel as kernel        # noqa: E402
import cohcut_train as train          # noqa: E402

from cohalign_core import (           # noqa: E402,F401
    Brickwork, build_channel_suite, teacher_background,
)
from cohcut_kernel import (           # noqa: E402,F401
    relative_phase_basis, gauge_null_basis, gauge_fix, gauge_leakage,
    draw_thetas, sector_inputs, all_gradients, gradient_kernel, haar_kernel,
    response_matrix, effective_dimension, greedy_compress,
    topk_direction_matrix, projector_distance, edge_eviction_map,
    evict_edges, gate_exactly_free,
)
from cohcut_train import (            # noqa: E402,F401
    make_task, Student, train_adam, population_risk,
)

__version__ = "1.0.0"
