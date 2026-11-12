# Extraction success includes the complete needle

An accepted tip exit, `outside` status, and an empty interaction track do not
prove that the needle tail has cleared the full pad. Extraction now also requires
`extraction_clearance_lower_bound_m > 0`, using actual needle pose and tissue
positions. The other conditions remain required: accurate accepted entry and
exit events, no physical failure, engaged length strictly below 10 micrometres,
and linear speed strictly below 10 mm/s. Angular speed is not limited and no
dwell is required: success does not establish a settled needle. This certifies
needle extraction only; there is no simulated suture thread.

New reference-check reports and pretraining datasets retain a `terminal_evidence`
record for every episode, copied after its final action and before any reset or
later physics step. It contains the actual extraction clearance bound, linear
speed in m/s, angular speed in rad/s, engaged track length in metres and status.
The top-level `extraction_success_requirements` records the current strict limits,
accepted-entry/exit tolerance and absence of angular-speed or dwell thresholds.
Unavailable or nonfinite measurements are JSON `null`, not zero. Clearance is
normally null for other stages; older archived datasets lack these additive fields.

`clearance.ExtractionClearance` computes an expensive geometric certificate once,
at the planner's final extraction pose (`finish_angle + needle_span`). It uses
the full closed rest-pad surface, including inactive regions, and the complete
connected authored needle capsule chain. Exact point-to-triangle distances at
polyline samples are reduced by the capsule radius, half the largest sample gap,
and a 1 nm numerical margin. A winding-number check establishes that the
reference chain lies outside tissue. Missing geometry, invalid mappings, open or
inconsistently oriented surfaces, degenerate triangles, invalid quaternions,
nonpositive capsule radius, and uncertifiable endpoints are rejected.

For each live state the lower bound is:

```text
C_live = C_reference
         - norm(current_translation - reference_translation)
         - 2 * maximum_local_centerline_radius * sin(relative_rotation_angle / 2)
         - 2 * maximum_local_centerline_radius * abs(norm(raw_quaternion)**2 - 1)
         - maximum_active_node_displacement_from_rest
```

The quaternion calculation uses the shortest relative rotation and treats `q`
and `-q` identically. The centerline displacement bound covers every point on
all straight capsule segments: the norm on each segment is bounded by its
endpoints. Spherical capsule radii do not require an extra rotation allowance.
The additional raw-quaternion term accounts for Warp's non-normalizing transform
formula. Near-unit input errors are tolerated, but cannot be silently erased
when certifying small positive clearances.
The active-node displacement bound covers every deformed surface point through
barycentric interpolation; inactive pad vertices remain fixed and the active
nodes must map exactly and uniquely into the full reference geometry.

This certificate relies on the source solver's volume-mesh contract: the full
surface is the outward boundary of the welded, positively oriented tetrahedral
pad, and accepted simulation states reject invalid volume or boundary motion.
The closure/orientation checks here are not a general validator for arbitrary
self-intersecting or oppositely oriented overlapping triangle soups.

For positive `C_live`, linearly interpolating corresponding centerline and
surface points from the certified reference to the current state cannot create
a crossing. The initial outside winding therefore persists. This is a sufficient
condition; a negative bound means **uncertified**, not necessarily collision.
The interpolation is a mathematical proof device, not an assumption about the
actual insertion trajectory. No historical or path-wide clearance is claimed.
A geometry-free `TaskProgress` fixture cannot establish extraction success.

The expensive query takes about 0.55 seconds once for the default full pad on
this machine. Each subsequent check requires only needle pose arithmetic and a
maximum over the active node displacements. It does not raycast the full pad or
change the physics solver during each control step.

## Historical recording and regression evidence

The original 840-step recording contains an actual clear final state in all
eight scenes. Its `first_success_step=672` used the older tip-status/empty-track
criterion and is historical bookkeeping, not a clearance certificate. A direct
CPU query of that step's saved needle pose against the **rest** pad returned
-0.33725 mm. The intermediate deformed pad was not archived, so a stronger claim
about that historical state would be unsupported.

Using the exact planner endpoint rebuilt with a CPU-only, zero-step scene, the
new online bound gives:

| Archived state | Tissue supplied to check | Bound in each of eight scenes |
| --- | --- | ---: |
| Planned clear endpoint | Full rest pad | +0.867073479 mm |
| Step 672 pose | Rest pad only | -2.976814111 mm |
| Step 708 pose | Rest pad only | +0.866896937 mm |
| Step 840 pose | Actual saved deformed pad | +0.867066249 mm |

The new rule rejects step 672 even with zero tissue displacement, and certifies
the actual final state. A subsequent fresh physical run with actual per-step
deformation first succeeded at step 700 in all eight scenes, with an online
bound of 0.03211 mm; its [full trace](validation/reference_extraction_certified.json)
and [final-state certificate](validation/reference_extraction_certified_clearance.json)
retain the evidence. The older run's exact first certified step cannot be
recovered without its intermediate tissue states. These bounds
are conservative rather than exact distances. The raw check, input SHA256s,
exact endpoint, and implementation hashes are in
[the CPU regression report](validation/extraction_guard_archive_check.json).
The separate archived final-state checker still performs direct queries against
the actual deformed full surface and also checks fixed nodes and tetrahedral
volumes. Its geometric utilities now come from the same `clearance.py` module.

CPU regression tests include an outside tip with an intersecting trailing shaft,
needle radius, coarse sample gaps, deformation, rotation and quaternion sign,
closed inactive tissue, malformed geometry, missing physical evidence, and
comparison of the online bound with direct deformed-surface queries.

## Feedback-reference extraction

A separate clean `FeedbackReferenceController(stage="extract")` run completed
**8/8 first episodes at step 700**, or 11.6667 simulated seconds, with no failures
or timeouts. It used eight physical worlds at the same canonical reset, no action
noise and the unchanged four substeps per 60 Hz control step. Wall time including
startup and cleanup was 113.20 s. Each world accepted 2,800 physical substeps with
zero refinements; the maximum coupling iteration count was 37–50 across worlds,
below the unchanged limit of 160.

| Actual first-terminal evidence | Range across eight worlds |
| --- | --- |
| Full-needle clearance lower bound | **+32.5256 to +32.5407 µm** |
| Engaged track length | 0 m |
| Linear speed | 0.123117 mm/s |
| Angular speed, measured but not limited | 8.770–8.775 mrad/s |
| Accepted first-entry error | 52.635–52.674 µm |
| Accepted goal-exit error | 34.297–34.311 µm |
| Command-to-measured translation error | 0.1381–0.1393 µm |
| Command-to-measured orientation error | 7.125–7.205 µrad |

The goal exit occurred at 3.804167 s; passing that event did not terminate the
extraction stage. At completion the measured nominal arc phase was
3.379184 rad, still about 0.38755 mm of arc short of the planner endpoint.
Completion is nevertheless supported by the **positive live full-shaft bound**;
it is not inferred from tip status, zero engagement or reaching a planned pose.
The reported bound is conservative, not an exact mesh separation distance.
Both recovery and servo-lag gates were fully open in the last pre-action
decision. Only the first/last decisions are saved, so this does not establish
that gates stayed open throughout the rollout.

The [raw terminal report](validation/feedback_extract_canonical.json),
[console log](validation/feedback_extract_canonical_console.txt),
[CPU audit](validation/feedback_extract_canonical_analysis.json) and
[artifact hashes](validation/feedback_extract_canonical_artifacts.json) retain
the evidence. All six recorded implementation hashes match source commit
`973b5f0489ae9fbf7a8a0a8c9d37bf5817bddaf7`. The embedded prerequisite scaling
gate passed all 12 checks for eight concurrent full-resolution scenes, with
7,205 vertices and 29,160 tetrahedra per scene; that earlier gate's workload was
free-air motion, while this new run supplies contact/extraction evidence.

This is geometric reference control, not a learned extraction policy or a
perturbed-start validation. The terminal report preserves the online certificate
but not the full terminal deformed mesh or every intermediate pose; the CPU audit
checks reported bounds and source identity rather than repeating a full-surface
distance query. No new video accompanies this run. The clock-reference video
above remains evidence of its own separate run. Angular settling, a dwell,
thread pull-through and articulated-robot behavior are not established.

## Learned state-policy extraction and earlier failed candidates

The 16/16 successful perturbed-reference demonstrations were used for separate
500- and 2,000-epoch behavior-cloning fits, both with zero PPO updates. Their
training losses are not clearance certificates. The 500-epoch candidate's
physical evaluation hit an external 600-second wall limit before producing its
final report or numerical trace. No physical success/failure count can be
recovered from that incomplete run. A contemporaneous MuJoCo acceleration warning
is preserved without assuming it caused the wall timeout or was an accepted
simulation state. See the [experiment and CPU fitting comparison](EXPERIMENTS.md#extraction-bc-candidates-and-an-incomplete-evaluation)
and [raw incomplete-evaluation evidence](validation/extract_bc_reset03_evaluation_incomplete.json).
The geometric reference's positive bounds must not be attributed to either
learned candidate.

The 2,000-epoch BC candidate then completed a separate canonical evaluation:
**0/8 full-extraction successes, eight task failures at steps 586–588, no episode
timeouts**. Every world had accepted entry and goal-exit events, but those events
were insufficient for the extraction certificate. The
[completed report](validation/extract_bc2000_canonical.json) and
[trace/report hashes](validation/extract_bc2000_canonical_artifacts.json)
retain all 4,694 first-episode transitions. This is a measured failed candidate,
distinct from the earlier incomplete 500-epoch evaluation. It does not change
the independently validated learned entry/exit results.
An [independent trace audit](validation/extract_bc2000_canonical_trace_analysis.json)
shows growing off-arc motion after accepted exit, with deformation and force
features far beyond the training demonstrations. The report does not identify
the exact solver failure cause.

A later canonical-start reference collection again passed 16/16 episodes, but
has only one unique initial state. Its 500-epoch BC checkpoint remains physically
untested. The separate 2,000-epoch BC checkpoint subsequently completed **8/8
learned full extractions at step 696**, with no failures or timeouts and zero PPO
updates. The [actual evaluation](validation/extract_bc_canonical2000_evaluation.json)
and [checkpoint/trace manifest](validation/extract_bc_canonical2000_evaluation_artifacts.json)
record positive post-action whole-needle clearance bounds of **+74.835–99.521 µm**.
This is learned privileged-state control at a repeated canonical start; it does
not establish stereo extraction or randomized-start robustness. The success
rule enforces the existing linear-speed and engagement limits, but exact
post-terminal velocity is not archived: trace velocities are pre-action. There
is no angular-speed or dwell requirement. See [the dataset comparison and fit provenance](EXPERIMENTS.md#canonical-extraction-dataset-and-learned-bc-extraction).

The [independent CPU audit](validation/extract_bc_canonical2000_audit.json)
reconstructs nonterminal post-step bounds from the next pre-action pose and
deformation within 9e-12 m. It also checks the final **pre-action** shaft against
the full rest pad, subtracting a conservative recorded deformation envelope;
that separate bound is +0.5246–0.5279 mm. This geometric check concerns a
different state and is not a terminal full-mesh certificate. The
[audit manifest](validation/extract_bc_canonical2000_audit_artifacts.json)
preserves the exact distinctions and source.

## Nominal camera coverage, without a visibility claim

The [CPU probe](../scripts/check_extraction_camera_coverage.py) uses the selected
exit student's recorded 192 by 144 stereo calibration and the archived insertion
plan. It places the authored needle at 1,001 evenly spaced nominal poses from
-0.245535 to 3.420199 radians, extending to `finish_angle + needle_span`.
At each sampled pose it tests the entire finite-radius capsule chain against
the four image-frustum side planes. The [report](validation/extraction_camera_coverage.json)
binds both input reports, the needle asset and source implementations by SHA-256.

No sampled pose leaves either image. Centerline horizontal ranges are 68.8–115.3
pixels in the left eye and 37.9–94.3 in the right; both vertical ranges are
18.4–96.6 pixels. The minimum capsule margin to an image-frustum side plane is
3.610 mm in each eye. This is a geometric camera margin, not tissue clearance.

The probe does not run physics or render images. It does not test tissue
occlusion, recognizable pixel detail, visibility under physical deviations or
feedback observability. Intermediate unsampled phases are not certified. Actual
current-camera extraction images still need inspection before a student run.

Reproduce from the repository root without GPU access:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=1 \
  .venv/bin/python scripts/check_extraction_camera_coverage.py \
  --camera-report docs/validation/exit_stereo_guided192_50.json \
  --plan-report docs/validation/feedback_exit_canonical.json \
  --output outputs/extraction_camera_coverage.json
```
