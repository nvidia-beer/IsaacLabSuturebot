# Extraction success includes the complete needle

An accepted tip exit, `outside` status, and an empty interaction track do not
prove that the needle tail has cleared the full pad. Extraction now also requires
`extraction_clearance_lower_bound_m > 0`, using actual needle pose and tissue
positions. The other conditions remain required: accurate accepted entry and
exit events, no physical failure, negligible engaged length, and low velocity.
This certifies needle extraction only; there is no simulated suture thread.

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
