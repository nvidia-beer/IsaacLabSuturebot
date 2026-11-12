# Terminal measurements in evaluation reports

Native Isaac Lab resets completed worlds before returning their next observations.
Evaluation therefore copies small measurements from the accepted worker state
inside `SutureEnv._get_dones`, before selective reset, and carries them separately
in `extras["suturebot_terminal"]`. Only completed worlds receive entries, and the
mapping is replaced on every control step so earlier episodes cannot leak into
later results. This reporting does not alter task decisions, actions, rewards,
or reset behavior.

Each first-episode result now includes `terminal_evidence`: the online extraction
clearance lower bound, linear speed in m/s, angular speed in rad/s, engaged track
length in meters, and interaction status. `terminal_state` records the accepted
needle pose, commanded target pose, world velocity, physical time, and failure
reason. Poses contain position in meters followed by quaternion xyzw; velocity
contains three linear components followed by three angular components. Arrays
are detached JSON lists. Unavailable or nonfinite measurements are `null`;
nonfinite pose/velocity vectors are represented by a whole-vector `null`.

The clearance value is the task's existing online conservative bound at the
terminal accepted state. This reporting does not archive the tissue mesh or
independently recompute capsule clearance against a saved terminal mesh. It also
does not add an angular-speed or dwell-time success criterion. Earlier evaluation
JSON files without these fields cannot recover the missing terminal measurements
from their returned reset observations; a new evaluation is needed.

CPU regression tests exercise the actual environment selective-reset hook with
mock workers, mutate the source arrays and diagnostics during reset, and confirm
that terminal values remain unchanged while active worlds retain their state.
These tests verify reporting semantics, not physical task success.
