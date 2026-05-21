"""Vendor wrappers + exports (DESIGN §10).

All entries here are opt-in. Functions defer their heavy imports
(``pyBigWig``, etc.) to call time per Principle 12, so
``import sclr.ext`` does not require any of them.
"""

from sclr.ext.export_ucsc import export_ucsc
from sclr.ext.scisox_bridge import scisox_bridge
from sclr.ext.splisosm import hsic_test

__all__ = ["export_ucsc", "hsic_test", "scisox_bridge"]
