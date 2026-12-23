"""Gen1 local-confirm shapes are all pre-captured; other shapes keep the two-slot budget (no GPU needed)."""

import math

from vision_shield.detection.plate_graph import LOCAL_SHAPES, MAX_OTHER_SHAPES, admits


def padded_local_shape(height, width):
    # quality.py / redaction.py local confirm: resize so the long side is 320, then Gen1 pads to multiples of 32
    scale = 320 / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    return (1, 3, math.ceil(h / 32) * 32, math.ceil(w / 32) * 32)


def test_every_local_crop_size_maps_to_a_precaptured_shape():
    seen = {padded_local_shape(h, w) for h in range(1, 700, 3) for w in range(1, 700, 3)}
    assert seen <= LOCAL_SHAPES
    assert len(LOCAL_SHAPES) == 19


def test_local_shapes_never_use_the_full_frame_budget():
    full_hd, four_k = (1, 3, 480, 640), (1, 3, 384, 1280)
    cached = sorted(LOCAL_SHAPES)
    assert admits(full_hd, cached) and admits(four_k, cached + [full_hd])
    assert not admits((1, 3, 736, 1280), cached + [full_hd, four_k])
    assert all(admits(shape, cached + [full_hd, four_k]) for shape in LOCAL_SHAPES)
    assert MAX_OTHER_SHAPES == 2
