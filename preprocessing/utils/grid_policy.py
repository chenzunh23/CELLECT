"""On-disk name contract for extra windows that close historical tiling gaps."""

GAP_PREFIX = "grid_gap_"
GRID_POLICY = "edge_aligned_legacy_plus_gap_v1"


def is_gap_tile(name: str) -> bool:
    # Older direct writers prepend a band and/or exposure to the tile name.
    return name.startswith(GAP_PREFIX) or "_" + GAP_PREFIX in name
