"""Startup mode and terrain material cache identity for the experimental vegetation overhaul."""
import os

ON = os.environ.get("BNE_VEG_OVERHAUL", "").strip().lower() in ("on", "1", "yes", "true")

_SPECIES_KERNELS = ("conifer_share", "species_groups", "conifer_odds", "veteran_oaks", "open_groups", "coast_palms",
                    "shrub_groups")


def terrain_key():
    # Only the experimental material map uses wetland and lavender indices.
    return (("veg-overhaul-materials", 2),) if ON else ()


def require_native():
    """Check the optional species interface without raising the legacy native version floor."""
    if not ON:
        return
    import fast

    missing = [name for name in _SPECIES_KERNELS if not callable(getattr(fast._ef, name, None))]
    if missing:
        raise fast.NativeMissing(
            f"Vegetation overhaul needs earthfast's species kernels: {', '.join(missing)}. "
            f"{fast.REBUILD}. Set BNE_VEG_OVERHAUL=off to start in legacy mode."
        )
