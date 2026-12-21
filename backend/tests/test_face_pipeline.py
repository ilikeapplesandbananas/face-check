import numpy as np
import pytest

from app.services.face_pipeline import (
    ARC_FACE_112_TEMPLATE,
    DetectedFace,
    ImageQualityError,
    _needs_upright_rotation,
    _umeyama_similarity_transform,
    align_face,
    ensure_face_size,
    laplacian_variance,
)
from app.services.scoring import calibrate_face_confidence, get_match_tier


def test_laplacian_variance_distinguishes_detail_from_flat_image() -> None:
    flat_image = np.full((160, 160, 3), 127, dtype=np.uint8)
    detailed_image = flat_image.copy()
    detailed_image[::4, :, :] = 255

    assert laplacian_variance(flat_image) == 0
    assert laplacian_variance(detailed_image) > 100


def test_face_size_gate_requires_both_dimensions() -> None:
    too_small = DetectedFace((0, 0, 47, 120), 0.99, ARC_FACE_112_TEMPLATE)
    with pytest.raises(ImageQualityError, match="too small"):
        ensure_face_size(too_small, min_size=48)

    valid_face = DetectedFace((0, 0, 48, 48), 0.99, ARC_FACE_112_TEMPLATE)
    ensure_face_size(valid_face, min_size=48)


def test_alignment_maps_canonical_landmarks_to_112_crop() -> None:
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    for x, y in ARC_FACE_112_TEMPLATE.astype(int):
        image[y, x] = (255, 255, 255)

    aligned = align_face(image, ARC_FACE_112_TEMPLATE)
    assert aligned.shape == (112, 112, 3)
    for x, y in ARC_FACE_112_TEMPLATE.astype(int):
        assert aligned[y, x].max() > 0


def test_umeyama_matches_similarity_transform_inverse() -> None:
    angle = 0.25
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    src = (ARC_FACE_112_TEMPLATE @ rot.T) * 1.7 + np.array([120.0, 90.0], dtype=np.float32)

    tform = _umeyama_similarity_transform(src, ARC_FACE_112_TEMPLATE)
    projected = (src @ tform[:, :2].T) + tform[:, 2]
    max_err = float(np.max(np.abs(projected - ARC_FACE_112_TEMPLATE)))
    assert max_err < 1e-3


def test_orientation_detection_identifies_rotations() -> None:
    assert _needs_upright_rotation(ARC_FACE_112_TEMPLATE) is None

    # Rotate canonical template 90 degrees clockwise around (56, 56)
    center = np.array([56.0, 56.0], dtype=np.float32)
    centered = ARC_FACE_112_TEMPLATE - center
    rot90_cw = np.column_stack([-centered[:, 1], centered[:, 0]]) + center
    assert _needs_upright_rotation(rot90_cw) is not None


def test_unified_confidence_calibration_and_tiers() -> None:
    high = calibrate_face_confidence(0.68)
    med = calibrate_face_confidence(0.50)
    low = calibrate_face_confidence(0.10)
    assert high > med > low
    assert high >= 90.0
    assert 80.0 <= med < 85.0
    assert get_match_tier(high, biometrically_verified=True) == "Definite Match"
    assert get_match_tier(high, biometrically_verified=False) == "Unverified Web Lead"
