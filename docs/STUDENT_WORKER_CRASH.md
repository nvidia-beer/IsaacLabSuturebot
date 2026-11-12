# Student worker exit: confirmed signal, unresolved native cause

The `exit_stereo_initialized` student training run completed learning iteration
17/192, then scene 2 exited while the parent was collecting a physical step.
The parent raised `RuntimeError: Scene 2 process exited unexpectedly` after an
`EOFError` on that worker's pipe. This is the consequence of the worker exit,
not its cause.

The system's `/var/log/apport.log` confirms **PID 2170985 received SIGSEGV
(signal 11) at 2026-11-12 03:58:52.339 +02:00**. The logged core limit was zero;
Apport then ignored the uv-managed Python executable because it did not belong
to a system package. No native core/backtrace was retained. See the
[diagnosis record](validation/exit_stereo_initialized_crash.json), which includes
the exact Apport excerpt, source log hashes, diagnostic configuration, and
evidence limitations, and the [unaltered failing-worker log](validation/exit_stereo_initialized_worker_002.log).

## What the logs establish

- Scene 2's log contains two `Timeout (0:02:00)!` headers from the temporary
  repeating `faulthandler.dump_traceback_later(120, repeat=True)` watchdog. These
  are scheduled diagnostic dumps, not worker receive-timeout exceptions.
- The second dump ends in the middle of its first frame, immediately after
  `numpy/_core/numeric.py`'s filename, before the line number or function name.
  There is no trailing newline, fatal-signal header, or Python exception.
- The first periodic sample places this worker in a device-to-host copy inside
  `mujoco_free_body.py::step`, called by the host coupling loop. Other workers'
  samples show ordinary coupling work or waiting for another command. They do
  not establish that one copy, trial, or physical frame lasted 120 seconds.
- MPS records this PID disconnecting at 03:58:53.352, followed by cleanup of the
  other clients. The private server and controller exited with status zero.
  No fatal CUDA fault is recorded. MPS's status-806 client-disconnect lines also
  occur during ordinary startup context changes and do not identify a faulting
  GPU operation.
- No OOM kill appeared in the inspected kernel journal. The inspecting
  application's post-mortem cgroup counters showed `oom=0` and `oom_kill=0`;
  these are not a retained snapshot of the exited worker's own cgroup.

The truncated dump and timing near the second 120-second interval make an
interaction with the diagnostic watchdog or its frame walking a plausible
explanation. **That explanation is unproven.** The filename alone does not
identify a faulting NumPy instruction. Without a native backtrace, memory
corruption elsewhere and other native failures cannot be separated from a
failure in the diagnostic itself.

## Next diagnostic step

Retry without the temporary `PYTHONPATH` diagnostic site and its repeating
watchdog. Fatal-only traceback handling can be enabled with
`PYTHONFAULTHANDLER=1`; it does not request scheduled frame walking. A successful
retry would support further investigation of the diagnostic interaction, not
prove its cause. If a crash recurs, retain the child exit code and a native
core/backtrace before changing solver behavior.

This incident does not establish accepted-substep exhaustion, relaxed
convergence, or an invalid physical state. The
[deterministic step-budget design](SOLVER_STEP_BUDGET.md) remains unimplemented.
Eight scenes, solver physics, convergence tolerances, and scaling gates are
unchanged. The earlier 298-second PPO rollout slowdown also remains a separate
unresolved observation; these logs do not demonstrate a shared cause.
