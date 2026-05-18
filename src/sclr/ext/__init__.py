"""Vendor wrappers + exports (DESIGN §10).

All entries here are opt-in. Functions defer their heavy imports
(``pyBigWig``, etc.) to call time per Principle 12, so
``import sclr.ext`` does not require any of them.
"""

from sclr.ext.export_ucsc import export_ucsc
from sclr.ext.scisox_bridge import scisox_bridge

__all__ = ["export_ucsc", "scisox_bridge"]
