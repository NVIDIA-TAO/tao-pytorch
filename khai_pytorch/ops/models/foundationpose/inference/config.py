# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every tunable constant of the inference fixes, in one place.

Lengths are metres and angles are degrees unless a name says otherwise.
Size-relative values scale with the mesh diameter. Absolute bounds account for sensor noise.
"""
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields


@dataclass
class FixConfig:
    """Configure depth refinement, pose selection and symmetry handling."""

    # ---- stage switches -----------------
    enable_modes: bool = True        # consider several distinct refined modes, not only the top score
    enable_icp: bool = True          # metric point-to-plane refinement on raw depth
    enable_rerank: bool = True       # let measured geometry overrule the learned ranking
    enable_symmetry: bool = True     # report one consistent member of each symmetry orbit

    # ---- candidate modes ---------------------------------------------------
    # Two refined candidates belong to the same mode when no sampled model
    # point moves more than this fraction of the diameter between them
    # (after allowing the declared symmetries).
    mode_tolerance_frac: float = 0.05
    max_modes: int = 8
    n_sample_points: int = 128

    # ---- region of interest -------------------------------------------------
    roi_margin_frac: float = 0.25    # of the larger mask-box side
    roi_margin_min_px: int = 16

    # ---- geometric evidence (observed depth + silhouette) -------------------
    # Truncation of the per-pixel depth disagreement:
    # clamp(max(frac * D, noise_gain * sensor roughness), min, max). The roughness
    # term keeps a noisy sensor from making every pose look wrong.
    tau_frac: float = 0.01
    tau_noise_gain: float = 3.0
    tau_min: float = 0.005
    tau_max: float = 0.030
    silhouette_band_px: int = 1       # mask outline tolerance, each side
    # Depth support needed before the evidence is allowed to change anything.
    min_support_px: int = 150
    min_support_frac_of_mask: float = 0.15

    # ---- point-to-plane refinement ------------------------------------------
    icp_iterations: int = 30
    icp_mask_margin_px: int = 2       # shrink the mask: ToF/stereo edges carry mixed pixels
    # Association gate, annealed from start to end over the iterations.
    icp_gate_start_frac: float = 0.05
    icp_gate_start_min: float = 0.020
    icp_gate_start_max: float = 0.080
    icp_gate_end_min: float = 0.005
    icp_gate_end_max: float = 0.020
    icp_max_incidence_deg: float = 80.0
    # Residual weighting. "huber" down-weights large residuals; "tukey" ignores them
    # entirely beyond ~4.7 residual scales, which suits a dominant surface with
    # structured outliers (flanges, fixtures, an inexact CAD).
    icp_kernel: str = "huber"
    icp_min_pairs: int = 100
    icp_min_pair_frac: float = 0.25   # of rendered-and-masked pixels with valid depth
    # Depth residuals are weighted by the sensor's own roughness, measured on the
    # object (not by the current misfit): sigma_d = clamp(gain * noise, min, max).
    icp_noise_gain: float = 2.0
    icp_noise_min: float = 0.0015
    icp_noise_max: float = 0.010
    # Lateral prior. v1 aligns the object in the image to about one pixel of its
    # 160 px crop (crop side = 1.2 x diameter). The metric step may not move model
    # points perpendicular to their viewing rays by more than about
    # max(crop_px * 1.2 * D / 160, px * Z / f, min) (one sigma).
    # Two forms of the prior are tried and the better-supported result is kept
    # (see geometry.refine): "points" suits plates, "frame" suits thick parts.
    icp_priors: tuple = ("points", "frame")
    icp_lateral_crop_px: float = 1.0
    icp_lateral_px: float = 1.0
    icp_lateral_min: float = 0.001
    icp_weak_frac: float = 0.50       # weak isotropic tie to the start, as a fraction of D
    icp_step_max_deg: float = 5.0
    icp_step_max_frac: float = 0.03
    # Acceptance of the whole correction (same spirit as plane_refinement.py).
    icp_max_rotation_deg: float = 25.0
    icp_max_translation_frac: float = 0.10
    icp_max_translation_min: float = 0.080
    icp_max_iou_drop: float = 0.05    # a correction may not trade silhouette overlap for depth fit
    # Do no harm: keep the correction only if the evidence cost falls by a clear margin.
    icp_min_gain_abs: float = 0.02
    icp_min_gain_rel: float = 0.05

    # ---- re-ranking -----------------------------------------------------------
    # Leave v1's winner unless another mode explains the measurement better
    # by at least this absolute and relative margin of the evidence cost,
    # without overlapping the mask less.
    rerank_margin_abs: float = 0.04
    rerank_margin_rel: float = 0.15
    rerank_max_iou_drop: float = 0.05
    # ... and it must either overlap the mask better, or win on cost by a large margin.
    rerank_min_iou_gain: float = 0.03
    rerank_strong_margin_abs: float = 0.10
    rerank_strong_margin_rel: float = 0.30

    # ---- acceptance signal ------------------------------------------------------
    # A pose is flagged as supported when enough of the object has depth, most of that
    # depth agrees with the CAD (within tau / 2), and the verifiable silhouette overlaps
    # the mask. These are starting values; calibrate them on your own rig and masks.
    accept_min_inlier: float = 0.60
    accept_min_iou: float = 0.60

    # ---- tracking -------------------------------------------------------------
    track_icp: bool = False           # per-frame metric refinement while tracking
    guard_every: int = 5              # frames between evidence checks while tracking
    guard_max_cost: float = 0.60
    guard_patience: int = 2           # consecutive failed checks before asking for re-registration
    # A fresh registration this far (in rotation) from the running track is a sudden turn. It
    # replaces the track only if the measurement prefers it by the full re-ranking margin
    # (absolute and relative); if the two are similar, the previous orientation is kept.
    sudden_turn_deg: float = 45.0
    # The same rule between two tracked frames: a pose that turns this far in one frame is
    # kept only if it explains the measurement clearly better than the previous orientation
    # fitted to the new frame.
    jump_rule: bool = True

    # ---- automatic symmetry (FixedFoundationPose(est, symmetry="auto")) -----------
    # The scene proposes: two poses at least this far apart in rotation that the measurement
    # supports equally (same margins as the re-ranking). Smaller differences are ordinary pose
    # noise and are left to the mode clustering.
    autosym_min_angle_deg: float = 15.0
    autosym_use_modes: bool = True           # also take hypotheses from v1's candidate modes at every registration
    # (a step of `sudden_turn_deg` between two tracked frames is a hypothesis as well)
    # The CAD decides: the part is symmetric under a turn when this share of its surface lands
    # on the surface within tolerance = max(frac * D, min). The fraction equals tau_frac, the
    # depth disagreement the evidence itself can resolve; the share is strict because a small
    # feature (a handle, a key) is exactly what makes two poses different.
    autosym_tolerance_frac: float = 0.01
    autosym_tolerance_min: float = 0.001
    autosym_min_coverage: float = 0.98
    autosym_orders: tuple = (2, 3, 4, 5, 6, 8, 10, 12)
    autosym_query_points: int = 6000
    autosym_retest_deg: float = 5.0          # a refused hypothesis is not examined again within this angle

    # ---- symmetry card (symcard: the CAD examined on its own, once, before any frame) ----
    # Hypotheses are turns of 360/n about axes spread over the hemisphere, ranked by a coarse
    # score (mean distance of a few moved surface points to the surface); the best ones are
    # registered onto the CAD and measured exactly.
    card_axes: int = 4000                    # about 2.3 deg between neighbouring axes
    card_gate_frac: float = 0.05             # a hypothesis is registered if most of the surface lands this close (of D)
    card_proposal_orders: tuple = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
    card_coarse_points: int = 400
    card_coarse_cap_frac: float = 0.10       # distances are truncated at this fraction of D in the coarse score
    card_neighbour_deg: float = 9.0          # a hypothesis must be the best among axes this close
    card_max_examined: int = 120
    card_max_order: int = 36                 # turn orders tested about a confirmed axis
    card_same_deg: float = 4.0               # two transforms closer than this are the same hypothesis
    # A turn is "exact" under the autosym_* rule above (share of surface within tolerance). It is
    # a "near" symmetry when the share is lower but at least this: the two poses are physically
    # different yet alike over most of the surface, so an estimator can confuse them.
    card_near_min_coverage: float = 0.80
    card_max_near: int = 8
    # A coloured CAD: an exact symmetry of the shape is kept only if the colour survives it too.
    # Measured as the share of the surface whose colour changes by more than 0.30 (RGB in 0..1)
    # under the symmetry, beyond the same share between neighbouring surface samples. Above this
    # the two poses look different to v1 and are kept apart like the sides of a near symmetry.
    card_colour_share: float = 0.12

    # ---- nearly symmetric parts (only with a symmetry card that lists near turns) ----------
    enable_near: bool = True
    # A second pose is "the other side" of a first when it is within this angle of first @ near turn.
    near_match_deg: float = 20.0
    # The two sides are compared only on pixels where they predict something different: both
    # cover the pixel with depths more than tau apart, or only one covers it and the other's
    # outline is more than `near_focus_sliver_px` away (a few millimetres or one or two pixels
    # are below what a depth map and a mask can be trusted for). On those pixels only two
    # things count against a side: the sensor sees through a surface it claims, or (with a
    # mask) it leaves an object pixel uncovered. See geometry.focused_evidence.
    near_focus_sliver_px: int = 3
    near_focus_min_px: int = 60
    near_focus_min_frac: float = 0.01        # of the pixels the CAD covers
    # The other side wins when this much more of the contested pixels count against the home
    # side than against it (shares in [0, 1]). It is set high on purpose: single checks are
    # noisy on parts whose sides differ by a few millimetres, and v1's own choice or the
    # running track is right far more often than a marginal check.
    near_focus_margin: float = 0.30
    near_switch_patience: int = 2            # decisive checks on different frames, in a row, before a track changes side
    near_check_every: int = 10               # frames between side checks while tracking (0: only at registrations)
    # Sides that also differ in colour (a coloured CAD): v1's own scorer is asked to rank a pose
    # against its exact mirror on the current image. The mirror wins when its score is higher by
    # this much in raw scorer units. Zero disables the appearance check.
    near_rgb_margin: float = 0.05

    def as_dict(self):
        """Return all inference options as a dictionary."""
        return asdict(self)

    @classmethod
    def from_mapping(cls, options):
        """Load explicitly supplied JSON options. Omitted fields use the production policy."""
        if not isinstance(options, Mapping):
            raise TypeError("FoundationPose fix options must be a mapping")
        known = {field.name: field for field in fields(cls)}
        values = {}
        for name, value in options.items():
            if name not in known:
                raise ValueError(f"Unknown FoundationPose fix option: {name}")
            kind = known[name].type
            if kind is float:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{name} requires a nonnegative finite number")
                value = float(value)
            elif kind is tuple:
                if not isinstance(value, (tuple, list)) or not value:
                    raise ValueError(f"{name} requires a nonempty sequence")
                value = tuple(value)
                if name == "icp_priors":
                    if any(v not in ("points", "frame") for v in value):
                        raise ValueError("icp_priors supports points and frame")
                elif any(type(v) is not int or v < 2 for v in value):
                    raise ValueError(f"{name} requires integer rotation orders of at least 2")
            elif type(value) is not kind or (kind is int and value < 0):
                raise ValueError(f"Invalid {name}: expected {kind.__name__}")
            if name == "icp_kernel" and value not in ("huber", "tukey"):
                raise ValueError("icp_kernel supports huber and tukey")
            values[name] = value
        config = cls(**values)
        for name in ("max_modes", "n_sample_points", "icp_iterations", "guard_patience",
                     "autosym_query_points", "card_axes", "card_coarse_points",
                     "near_switch_patience", "near_focus_margin", "tau_min", "icp_noise_min",
                     "icp_lateral_min", "icp_weak_frac", "autosym_tolerance_min"):
            if getattr(config, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if config.card_max_order < 2:
            raise ValueError("card_max_order must be at least 2")
        for minimum, maximum in (("tau_min", "tau_max"), ("icp_noise_min", "icp_noise_max"),
                                 ("icp_gate_start_min", "icp_gate_start_max"),
                                 ("icp_gate_end_min", "icp_gate_end_max")):
            if getattr(config, minimum) > getattr(config, maximum):
                raise ValueError(f"{minimum} exceeds {maximum}")
        return config

    def tau(self, diameter, noise_m=None):
        """Return the depth agreement tolerance in metres for this object and noise level."""
        t = self.tau_frac * diameter
        if noise_m:
            t = max(t, self.tau_noise_gain * noise_m)
        return float(min(max(t, self.tau_min), self.tau_max))

    def gate_start(self, diameter):
        """Return the initial ICP correspondence distance limit in metres."""
        return float(min(max(self.icp_gate_start_frac * diameter, self.icp_gate_start_min),
                         self.icp_gate_start_max))

    def sigma_lateral(self, diameter, depth_m, focal_px):
        """Return the lateral ICP prior's standard deviation in metres."""
        return float(max(self.icp_lateral_crop_px * 1.2 * diameter / 160., self.icp_lateral_px * depth_m / focal_px,
                         self.icp_lateral_min))

    def sigma_depth(self, noise_m):
        """Return the depth standard deviation in metres, clipped to the configured range."""
        return float(min(max(self.icp_noise_gain * noise_m, self.icp_noise_min), self.icp_noise_max))

    def max_translation(self, diameter):
        """Return the largest translation correction allowed for this object, in metres."""
        return float(max(self.icp_max_translation_frac * diameter, self.icp_max_translation_min))
