"""AstroPhotoNet for stretched RGB images."""

BASELINE = "astrobeauty-naf-unet-v6"
LEGACY = "astrobeauty-naf-unet-v6.4"
ARCHITECTURE = "astrophotonet-naf-unet-v6.5"


def checkpoint_architecture(value):
    # The rename did not change the V6.5 tensor layout.
    if value in ("astrobeauty-naf-unet-v6.5", "astroloom-naf-unet-v6.5"):
        return ARCHITECTURE
    return value
