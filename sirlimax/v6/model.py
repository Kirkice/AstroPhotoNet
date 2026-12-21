from ..joint import JOINT, JointRestorer
from . import ARCHITECTURE


class AstroBeauty(JointRestorer):
    """V6 compatibility baseline: identical parameter names and inference to V4."""

    def __init__(self, width: int = 32):
        # JointRestorer selects the wavelet and frame tone heads by architecture.
        super().__init__(width, architecture=JOINT)
        self.architecture = ARCHITECTURE
        self.width = width
