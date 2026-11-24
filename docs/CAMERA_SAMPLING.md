# Stereo camera configuration

The default task renders **192 × 144 pixels per eye** with two temporal frames.
Its 12-channel observation order is previous left RGB, previous right RGB,
current left RGB, current right RGB. The default student consumes these images;
the optional `stereo-command` input also includes commanded tool state.

The default `auto` camera is a synthetic rectified pair with a 6 mm baseline and
48-degree vertical field of view. The task uses `camera_distance_scale = 0.65`
for its insertion workspace. Both eyes render the same accepted physical state,
including the needle, tool bodies, thread and full tissue surface.

## Generate a fresh preview

After installation, run from the repository root:

```bash
scripts/with_mps.py .venv/bin/python scripts/render_stereo.py \
  --control-mode physical_grasp --num-envs 8 --steps 48 \
  --width 192 --height 144 --render-appearance surgical \
  --output outputs/new_stereo_preview
```

The script closes the finite jaws, then ramps a small Cartesian command. It writes
`initial.png` and `final.png` with one left/right row per world, separate eye images
for world 0, `report.json` with camera and scene metadata, and `render_state.npz`
with the accepted physical states. This is a scene preview, not a learned-policy
evaluation. Use a fresh output directory for each configuration.

Inspect the entire needle, jaws and thread in both eyes. Check their sampling and
occlusion throughout the motion and across the reset variations you intend to
train. Geometry inside the image frustum can still be hidden by tissue or a tool;
image coverage alone does not establish metric accuracy or control precision.

## Configure training cameras

Training and evaluation expose these options through their module CLIs:

| Option | Purpose |
| --- | --- |
| `--image-size WIDTH HEIGHT` | Set per-eye resolution. |
| `--camera-source auto` | Use the synthetic workspace camera pair. |
| `--camera-distance-scale SCALE` | Change the synthetic pair's distance from the workspace. |
| `--camera-source recording` | Use the bundled recording's fitted optical cameras. |
| `--render-appearance surgical` | Render the authored scene and current physical bodies. |
| `--render-appearance minimal` | Use the simpler diagnostic appearance. |

Higher resolution increases rendering and policy cost. A closer camera magnifies
the needle but can crop the shaft or tools. Check a new configuration before
training. `scripts/render_stereo.py --help` lists the preview's own options;
its resolution flags are `--width` and `--height`, and it uses the default synthetic
distance scale.

For a fresh recording-camera preview, add `--recording-cameras` to the preview
command and choose another output directory. These cameras are fitted estimates
with different optical rotations, not a rectified measured calibration. The
renderer transforms them into native FEM coordinates using the inverse phantom
placement. See [recording conventions and material bindings](DATA.md).

Student checkpoints bind image dimensions, optical matrices, camera order,
temporal history and rendering appearance. Resume or evaluate with the saved
configuration; changing that contract requires a new student run. For task setup,
see [Isaac Lab integration](ISAACLAB_INTEGRATION.md), and for parallel rendering
and training setup, see [performance guidance](PERFORMANCE.md).
