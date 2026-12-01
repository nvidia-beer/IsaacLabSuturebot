"""Path-trace the measured motion of a dVRK recording as its endoscope camera saw it, to compare with that camera's
images: the tools and the cameras are posed from the recording, frame by frame; the phantom does not move.

    python scripts/render_recording.py [--recording tissue3_215248_pickup] [--camera left]

Each frame, at the camera's resolution, is saved under its source frame number, as the recording's images are.
"""

import argparse
from pathlib import Path

import numpy as np
import warp as wp
from newton_solver_suturebot import Recording
from PIL import Image

from isaaclab_suturebot.render import open_recording_stage

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--recording", default="tissue3_215248_pickup", help="Name of a bundled recording.")
parser.add_argument("--camera", default="left", help="The recording's camera to render.")
parser.add_argument("--width", type=int, help="Frame width [px]; the camera's own by default.")
parser.add_argument("--height", type=int, help="Frame height [px]; the camera's own by default.")
parser.add_argument("--output", type=Path, default=Path("outputs/recording"), help="Directory of the stage and frames.")
parser.add_argument("--device", default="cuda:0")
args = parser.parse_args()

recording = Recording(args.recording)
pixels_x, pixels_y = recording.cameras[args.camera]["image_size"]
args.output.mkdir(parents=True, exist_ok=True)
stage = args.output / "stage.usda"
renderer = open_recording_stage(
    stage, recording, args.camera, args.width or pixels_x, args.height or pixels_y, args.device
)
poses = wp.empty(len(recording.body_paths), dtype=wp.transform, device=args.device)
for frame in range(recording.first_frame, recording.last_frame + 1):
    poses.assign(recording.body_poses[frame].astype(np.float32))
    image = renderer.render(poses)
    Image.fromarray(image.cpu().numpy()).save(args.output / f"{frame:06d}.png")
renderer.close()
print(f"[INFO]: Frames {recording.first_frame} to {recording.last_frame}, recorded at {recording.nominal_fps:g} fps.")
