"""Comprehensive tests for M5 deterministic synthetic corruptions."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from retinagate.corruptions import (
    CORRUPTION_FAMILIES,
    CORRUPTION_METADATA,
    EXPECTED_IMAGE_SHAPE,
    PARAMETERS,
    SEVERITY_LEVELS,
    apply_corruption,
    corruption_spec_sha256,
    derive_corruption_seed,
    get_corruption_spec,
)
from retinagate.corruptions.synthetic import _foreground_mask
from retinagate.preprocessing import (
    crop_fov_and_pad_square,
    load_preprocess_spec,
    normalize_rgb_uint8,
)
from retinagate.quality import compute_quality_diagnostics

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_FAMILIES = {
    "gaussian_blur",
    "motion_blur",
    "defocus",
    "under_exposure",
    "over_exposure",
    "low_contrast",
    "synthetic_glare",
    "additive_noise",
    "jpeg_compression",
    "partial_occlusion",
}

CHANNEL_EQUIVARIANT_FAMILIES = (
    "gaussian_blur",
    "motion_blur",
    "defocus",
    "under_exposure",
    "over_exposure",
    "low_contrast",
    "synthetic_glare",
    "partial_occlusion",
)

SEEDED_FAMILIES = (
    "motion_blur",
    "synthetic_glare",
    "additive_noise",
    "partial_occlusion",
)

FOV_AWARE_FAMILIES = (
    "low_contrast",
    "synthetic_glare",
    "additive_noise",
    "partial_occlusion",
)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)))


@pytest.fixture
def sample_image() -> np.ndarray:
    rng = np.random.default_rng(12345)
    return rng.integers(20, 230, size=EXPECTED_IMAGE_SHAPE, dtype=np.uint8)


@pytest.fixture
def fundus_like_image() -> np.ndarray:
    """Synthetic 512x512 RGB fundus-like image with black top/bottom margins and vessels."""
    h, w = EXPECTED_IMAGE_SHAPE[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    inside_circle = r2 <= (0.45 * w) ** 2
    inside_rect = (yy >= 80) & (yy <= 431)
    fov = inside_circle & inside_rect

    img = np.zeros(EXPECTED_IMAGE_SHAPE, dtype=np.uint8)
    rng = np.random.default_rng(987)
    texture = rng.normal(0.0, 6.0, size=(h, w))

    # Realistic multi-scale fundus RGB profile (R > G > B) plus vessels + bright disc.
    vessel_wave = (
        12.0 * np.sin(xx / 4.0) * np.cos(yy / 5.0)
        + 10.0 * np.cos(xx / 11.0 + yy / 9.0)
    )
    disc = np.exp(-(((xx - 170.0) ** 2 + (yy - 250.0) ** 2) / (2.0 * 22.0**2))) * 85.0

    r_ch = np.clip(165.0 + 0.5 * vessel_wave + disc + texture, 25, 250)
    g_ch = np.clip(95.0 + vessel_wave + 0.85 * disc + texture, 15, 245)
    b_ch = np.clip(45.0 + 0.4 * vessel_wave + 0.60 * disc + texture, 10, 220)

    img[fov, 0] = r_ch[fov].astype(np.uint8)
    img[fov, 1] = g_ch[fov].astype(np.uint8)
    img[fov, 2] = b_ch[fov].astype(np.uint8)
    return img


def test_registered_families_severities_and_spec_hash() -> None:
    assert len(CORRUPTION_FAMILIES) == 10
    assert set(CORRUPTION_FAMILIES) == EXPECTED_FAMILIES
    assert SEVERITY_LEVELS == (1, 2, 3, 4, 5)

    for family in CORRUPTION_FAMILIES:
        assert len(PARAMETERS[family]) == 5
        assert family in CORRUPTION_METADATA
        assert "description" in CORRUPTION_METADATA[family]

    spec = get_corruption_spec()
    assert spec["expected_image_shape"] == [512, 512, 3]
    digest_1 = corruption_spec_sha256()
    digest_2 = corruption_spec_sha256()
    assert len(digest_1) == 64
    assert digest_1 == digest_2


def test_corruption_spec_hash_sensitivity(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline_hash = corruption_spec_sha256()
    original_tuple = PARAMETERS["gaussian_blur"]
    try:
        monkeypatch.setitem(
            PARAMETERS, "gaussian_blur", (0.6, 1.0, 1.5, 2.0, 2.5)
        )
        modified_hash = corruption_spec_sha256()
        assert modified_hash != baseline_hash
    finally:
        monkeypatch.undo()
    assert PARAMETERS["gaussian_blur"] == original_tuple
    assert corruption_spec_sha256() == baseline_hash


@pytest.mark.parametrize("family", CORRUPTION_FAMILIES)
@pytest.mark.parametrize("severity", SEVERITY_LEVELS)
def test_corruption_output_contract(sample_image: np.ndarray, family: str, severity: int) -> None:
    result = apply_corruption(sample_image, family, severity, seed=2026)

    assert result.shape == EXPECTED_IMAGE_SHAPE
    assert result.dtype == np.uint8
    assert result.flags["C_CONTIGUOUS"]
    assert result is not sample_image
    assert not np.shares_memory(result, sample_image)


@pytest.mark.parametrize("family", CORRUPTION_FAMILIES)
@pytest.mark.parametrize("severity", SEVERITY_LEVELS)
def test_corruption_is_deterministic(
    fundus_like_image: np.ndarray, family: str, severity: int
) -> None:
    seed = derive_corruption_seed("train/IDRiD_001", family, base_seed=2026)
    first = apply_corruption(fundus_like_image, family, severity, seed=seed)
    second = apply_corruption(fundus_like_image, family, severity, seed=seed)

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("family", CORRUPTION_FAMILIES)
def test_corruption_does_not_modify_source_or_readonly_input(
    fundus_like_image: np.ndarray, family: str
) -> None:
    original = fundus_like_image.copy()
    apply_corruption(fundus_like_image, family, severity=3, seed=2026)
    np.testing.assert_array_equal(fundus_like_image, original)

    readonly_copy = fundus_like_image.copy()
    readonly_copy.setflags(write=False)
    out = apply_corruption(readonly_copy, family, severity=3, seed=2026)
    assert out.flags["WRITEABLE"]
    np.testing.assert_array_equal(readonly_copy, original)


@pytest.mark.parametrize("family", SEEDED_FAMILIES)
def test_seeded_corruptions_vary_across_distinct_seeds(
    fundus_like_image: np.ndarray, family: str
) -> None:
    first = apply_corruption(fundus_like_image, family, severity=3, seed=100)
    second = apply_corruption(fundus_like_image, family, severity=3, seed=200)
    assert not np.array_equal(first, second)


def test_derive_corruption_seed_is_paired_deterministic_and_sensitive() -> None:
    seeds_across_severities = [
        derive_corruption_seed("train/IDRiD_001", "gaussian_blur", base_seed=2026)
        for _ in SEVERITY_LEVELS
    ]
    assert len(set(seeds_across_severities)) == 1
    s1 = seeds_across_severities[0]
    assert isinstance(s1, int)
    assert s1 >= 0

    assert s1 != derive_corruption_seed("train/IDRiD_002", "gaussian_blur", base_seed=2026)
    assert s1 != derive_corruption_seed("train/IDRiD_001", "defocus", base_seed=2026)
    assert s1 != derive_corruption_seed("train/IDRiD_001", "gaussian_blur", base_seed=42)

    with pytest.raises(ValueError):
        derive_corruption_seed("", "gaussian_blur")
    with pytest.raises(ValueError):
        derive_corruption_seed("train/IDRiD_001", "bad")
    with pytest.raises(ValueError):
        derive_corruption_seed("train/IDRiD_001", "gaussian_blur", base_seed=-1)
    with pytest.raises(TypeError):
        derive_corruption_seed("train/IDRiD_001", "gaussian_blur", base_seed=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("family", CHANNEL_EQUIVARIANT_FAMILIES)
def test_rgb_channel_equivariance_for_symmetric_corruptions(
    fundus_like_image: np.ndarray, family: str
) -> None:
    swapped_in = np.ascontiguousarray(fundus_like_image[..., ::-1])
    out_rgb = apply_corruption(fundus_like_image, family, severity=2, seed=2026)
    out_bgr = apply_corruption(swapped_in, family, severity=2, seed=2026)
    np.testing.assert_array_equal(out_bgr, out_rgb[..., ::-1])


@pytest.mark.parametrize("family", ("additive_noise", "jpeg_compression"))
def test_rgb_channel_ordering_preserved_without_bgr_swap(
    fundus_like_image: np.ndarray, family: str
) -> None:
    fov = fundus_like_image.max(axis=2) > 8
    out_rgb = apply_corruption(fundus_like_image, family, severity=3, seed=2026)
    means_rgb = out_rgb[fov].mean(axis=0)
    assert means_rgb[0] > means_rgb[1] > means_rgb[2]

    swapped = np.ascontiguousarray(fundus_like_image[..., ::-1])
    out_swapped = apply_corruption(swapped, family, severity=3, seed=2026)
    means_swapped = out_swapped[fov].mean(axis=0)
    assert means_swapped[2] > means_swapped[1] > means_swapped[0]


@pytest.mark.parametrize("family", CORRUPTION_FAMILIES)
def test_severity_progression_is_strictly_monotonic_in_rmse(
    fundus_like_image: np.ndarray, family: str
) -> None:
    seed = derive_corruption_seed("train/SYNTH_001", family, base_seed=2026)
    rmses = [
        _rmse(fundus_like_image, apply_corruption(fundus_like_image, family, sev, seed=seed))
        for sev in SEVERITY_LEVELS
    ]
    assert rmses[0] > 0.0
    assert all(rmses[i] < rmses[i + 1] for i in range(4)), (
        f"Expected strictly increasing RMSE for {family}, got {rmses}"
    )


def test_directional_quality_diagnostics_across_severities(fundus_like_image: np.ndarray) -> None:
    clean_q = compute_quality_diagnostics(fundus_like_image)

    def sweep(family: str) -> list[dict[str, float | bool]]:
        seed = derive_corruption_seed("train/SYNTH_001", family, base_seed=2026)
        return [
            compute_quality_diagnostics(
                apply_corruption(fundus_like_image, family, sev, seed=seed)
            )
            for sev in SEVERITY_LEVELS
        ]

    for blur_fam in ("gaussian_blur", "motion_blur", "defocus"):
        qs = sweep(blur_fam)
        laps = [float(q["blur_laplacian_var"]) for q in qs]
        tgrad = [float(q["blur_tenengrad"]) for q in qs]
        assert laps[-1] < laps[0] < float(clean_q["blur_laplacian_var"])
        assert tgrad[0] < float(clean_q["blur_tenengrad"])
        assert all(tgrad[i] > tgrad[i + 1] for i in range(4)), (blur_fam, tgrad)

    under_luma = [float(q["exposure_mean_luma"]) for q in sweep("under_exposure")]
    assert under_luma[0] < float(clean_q["exposure_mean_luma"])
    assert all(under_luma[i] > under_luma[i + 1] for i in range(4))

    over_qs = sweep("over_exposure")
    over_luma = [float(q["exposure_mean_luma"]) for q in over_qs]
    assert over_luma[0] > float(clean_q["exposure_mean_luma"])
    assert all(over_luma[i] < over_luma[i + 1] for i in range(4))
    assert float(over_qs[-1]["glare_saturated_fraction"]) > float(
        over_qs[0]["glare_saturated_fraction"]
    )

    contrast_qs = sweep("low_contrast")
    contrast_stds = [float(q["exposure_std_luma"]) for q in contrast_qs]
    assert contrast_stds[0] < float(clean_q["exposure_std_luma"])
    assert all(contrast_stds[i] > contrast_stds[i + 1] for i in range(4))
    assert all(
        np.isclose(
            float(q["framing_fov_area_ratio"]),
            float(clean_q["framing_fov_area_ratio"]),
            atol=1e-6,
        )
        for q in contrast_qs
    )

    glare_qs = sweep("synthetic_glare")
    glare_fracs = [float(q["glare_saturated_fraction"]) for q in glare_qs]
    assert glare_fracs[-1] > glare_fracs[0] > float(clean_q["glare_saturated_fraction"])
    assert all(glare_fracs[i] <= glare_fracs[i + 1] for i in range(4))

    occ_fovs = [float(q["framing_fov_area_ratio"]) for q in sweep("partial_occlusion")]
    assert occ_fovs[0] < float(clean_q["framing_fov_area_ratio"])
    assert all(occ_fovs[i] > occ_fovs[i + 1] for i in range(4))


@pytest.mark.parametrize("family", FOV_AWARE_FAMILIES)
@pytest.mark.parametrize("severity", SEVERITY_LEVELS)
def test_fov_aware_all_black_returns_unchanged_fresh_copy(family: str, severity: int) -> None:
    black = np.zeros(EXPECTED_IMAGE_SHAPE, dtype=np.uint8)
    out = apply_corruption(black, family, severity, seed=2026)

    np.testing.assert_array_equal(out, black)
    assert out is not black
    assert not np.shares_memory(out, black)
    assert out.dtype == np.uint8
    assert out.shape == EXPECTED_IMAGE_SHAPE
    assert out.flags["C_CONTIGUOUS"]
    assert out.flags["WRITEABLE"]


@pytest.mark.parametrize("family", FOV_AWARE_FAMILIES)
@pytest.mark.parametrize("severity", SEVERITY_LEVELS)
def test_fov_aware_preserves_black_padding_on_fundus_like_image(
    fundus_like_image: np.ndarray, family: str, severity: int
) -> None:
    fov = fundus_like_image.max(axis=2) > 8
    seed = derive_corruption_seed("train/PAD_CHECK", family, base_seed=2026)
    out = apply_corruption(fundus_like_image, family, severity, seed=seed)

    assert not np.all(fov)
    np.testing.assert_array_equal(out[~fov], fundus_like_image[~fov])


def test_partial_occlusion_non_rectangular_fov_preserves_outside_pixels() -> None:
    h, w = EXPECTED_IMAGE_SHAPE[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    # Non-rectangular diamond FOV with bright pixels (>8) and non-zero dim background (<=8).
    diamond_fov = (np.abs(xx - 256) + np.abs(yy - 256)) <= 160
    img = np.full(EXPECTED_IMAGE_SHAPE, fill_value=[3, 5, 4], dtype=np.uint8)
    img[diamond_fov] = np.array([180, 110, 60], dtype=np.uint8)

    seed = derive_corruption_seed("train/DIAMOND", "partial_occlusion", base_seed=2026)
    occluded_masks = []
    for sev in SEVERITY_LEVELS:
        out = apply_corruption(img, "partial_occlusion", sev, seed=seed)
        # Non-foreground pixels (including in rows intersecting the occlusion band) stay untouched.
        np.testing.assert_array_equal(out[~diamond_fov], img[~diamond_fov])
        zeroed_fg = diamond_fov & np.all(out == 0, axis=2)
        assert int(zeroed_fg.sum()) > 0
        occluded_masks.append(zeroed_fg)

    # Paired seed keeps nested occlusion progression as severity grows from 1 to 5.
    for i in range(4):
        assert int(occluded_masks[i].sum()) < int(occluded_masks[i + 1].sum())
        assert np.all(occluded_masks[i] <= occluded_masks[i + 1])


def test_foreground_mask_matches_preprocess_fov_semantics() -> None:
    import cv2

    from retinagate.corruptions import FOV_LUMINANCE_THRESHOLD

    spec = load_preprocess_spec(REPO_ROOT / "configs" / "preprocess_spec.json")
    threshold = int(spec["fov_crop"]["luminance_threshold"])
    assert threshold == FOV_LUMINANCE_THRESHOLD == 8

    # Representative RGB pixels across background, agreeing foreground, and pixels where
    # max-channel thresholding (> 8) and BT.601 RGB2GRAY thresholding (> 8) disagree.
    img = np.zeros(EXPECTED_IMAGE_SHAPE, dtype=np.uint8)
    # Background boundary cases (both max-channel and grayscale <= 8 -> False)
    img[10, 10] = [0, 0, 0]
    img[10, 11] = [8, 8, 8]
    img[10, 12] = [8, 0, 0]
    # Agreeing foreground (> 8 in both max-channel and grayscale -> True)
    img[20, 20] = [180, 100, 50]
    img[20, 21] = [9, 9, 9]
    # Disagreeing pixels: max-channel > 8 (True), but BT.601 grayscale <= 8 (False)
    disagree_pixels = {
        (30, 30): [20, 0, 0],
        (30, 31): [0, 0, 50],
        (30, 32): [10, 8, 0],
    }
    for (y, x), rgb_val in disagree_pixels.items():
        img[y, x] = rgb_val

    m5_mask = _foreground_mask(img)
    preprocess_max_mask = img.max(axis=2) > threshold
    gray_mask = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > threshold

    np.testing.assert_array_equal(m5_mask, preprocess_max_mask)
    for y, x in disagree_pixels:
        assert bool(preprocess_max_mask[y, x]) is True
        assert bool(m5_mask[y, x]) is True
        assert bool(gray_mask[y, x]) is False

    # End-to-end check against crop_fov_and_pad_square using a 140x140 patch (> 5% of 512x512)
    # filled solely with disagreeing pixel (0, 0, 50): preprocessing crops it as FOV, and
    # _foreground_mask identifies that exact patch rather than skipping it as empty.
    patch_img = np.zeros(EXPECTED_IMAGE_SHAPE, dtype=np.uint8)
    patch_img[186:326, 186:326] = [0, 0, 50]
    cropped = crop_fov_and_pad_square(
        patch_img,
        luminance_threshold=threshold,
        min_fg_fraction=float(spec["fov_crop"]["min_fg_fraction"]),
        pad_value=int(spec["fov_crop"]["pad_value"]),
    )
    assert cropped.shape == (140, 140, 3)

    patch_mask = _foreground_mask(patch_img)
    assert int(patch_mask.sum()) == 140 * 140
    assert bool(np.all(patch_mask[186:326, 186:326]))
    assert not bool(np.any(_foreground_mask(np.zeros(EXPECTED_IMAGE_SHAPE, dtype=np.uint8))))


def test_integration_before_imagenet_normalization(fundus_like_image: np.ndarray) -> None:
    spec = load_preprocess_spec(REPO_ROOT / "configs" / "preprocess_spec.json")
    corrupted = apply_corruption(fundus_like_image, "gaussian_blur", severity=2, seed=2026)
    tensor = normalize_rgb_uint8(corrupted, spec)
    assert tensor.shape == (3, 512, 512)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_cached_image_file_never_modified_if_present() -> None:
    sample_cache = REPO_ROOT / "cache" / "idrid_512" / "train" / "IDRiD_001.png"
    if not sample_cache.exists():
        pytest.skip("Local train cache not present")

    import cv2

    before_sha = hashlib.sha256(sample_cache.read_bytes()).hexdigest()
    bgr = cv2.imread(str(sample_cache), cv2.IMREAD_COLOR)
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    snapshot = rgb.copy()

    for fam in CORRUPTION_FAMILIES:
        seed = derive_corruption_seed("train/IDRiD_001", fam, base_seed=2026)
        out = apply_corruption(rgb, fam, severity=5, seed=seed)
        assert out.shape == EXPECTED_IMAGE_SHAPE
        assert out.dtype == np.uint8

    np.testing.assert_array_equal(rgb, snapshot)
    after_sha = hashlib.sha256(sample_cache.read_bytes()).hexdigest()
    assert after_sha == before_sha


@pytest.mark.parametrize("severity", [0, 6, -1, True, False, 1.0, 1.5, "3", None])
def test_invalid_severity_rejected(sample_image: np.ndarray, severity: object) -> None:
    with pytest.raises(ValueError):
        apply_corruption(sample_image, "gaussian_blur", severity)  # type: ignore[arg-type]


@pytest.mark.parametrize("family", ["unknown", "", "gauss", 123, None])
def test_unknown_family_rejected(sample_image: np.ndarray, family: object) -> None:
    with pytest.raises(ValueError):
        apply_corruption(sample_image, family, severity=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_shape",
    [
        (512, 512),
        (512, 512, 1),
        (512, 512, 4),
        (256, 256, 3),
        (512, 256, 3),
        (1, 512, 512, 3),
    ],
)
def test_invalid_image_shape_rejected(bad_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        apply_corruption(np.zeros(bad_shape, dtype=np.uint8), "gaussian_blur", severity=1)


@pytest.mark.parametrize("bad_dtype", [np.float32, np.float64, np.int32, np.uint16, np.bool_])
def test_invalid_image_dtype_rejected(bad_dtype: np.dtype[object]) -> None:
    with pytest.raises(TypeError):
        apply_corruption(
            np.zeros(EXPECTED_IMAGE_SHAPE, dtype=bad_dtype), "gaussian_blur", severity=1
        )


def test_non_array_image_rejected() -> None:
    with pytest.raises(TypeError):
        apply_corruption([[[0, 0, 0]]], "gaussian_blur", severity=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_seed", [1.5, "2026", True, False, None])
def test_invalid_seed_type_rejected(sample_image: np.ndarray, bad_seed: object) -> None:
    with pytest.raises(TypeError):
        apply_corruption(
            sample_image, "additive_noise", severity=2, seed=bad_seed  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_seed", [-1, -999])
def test_negative_seed_rejected(sample_image: np.ndarray, bad_seed: int) -> None:
    with pytest.raises(ValueError):
        apply_corruption(sample_image, "additive_noise", severity=2, seed=bad_seed)
