"""Path-trace an example of the SutureBot solver, lit as the endoscope lights its view: the example runs its own
simulation, and OVRTX renders each of its frames (``ViewerOvrtx``), saved as a PNG.

    python scripts/render_example.py fem_needle_grasp --num-frames 1860
    python scripts/render_example.py fem_tool_tissue --contact swept --start-phase pinch --num-frames 0

The arguments after the example's name are its own; ``--num-frames 0`` runs the pinch example to the end of its path.
``--eye``, ``--target`` and ``--fov`` replace the example's camera. The viewer reads the position and the ``look_at``
target that an example sets, not a pitch and yaw: the other examples need ``--eye`` and ``--target``.
"""

import argparse
import runpy
import sys
from pathlib import Path

import newton.viewer
import numpy as np

from isaaclab_suturebot.render import ViewerOvrtx

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("example", help="Name of the example, e.g. fem_tool_tissue.")
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=540)
parser.add_argument("--output", type=Path, help="Directory of the frames; outputs/examples/<example> by default.")
parser.add_argument("--eye", type=float, nargs=3, help="Camera position [m]; the example's own camera by default.")
parser.add_argument("--target", type=float, nargs=3, help="What the camera given by --eye looks at [m].")
parser.add_argument("--fov", type=float, default=50.0, help="Vertical field of view of that camera [deg].")
args, example_args = parser.parse_known_args()
output = args.output or Path("outputs/examples") / args.example


class Viewer(ViewerOvrtx):
    """The OpenGL viewer that the example asks for, without a window: it saves the path-traced frames."""

    def __init__(self, headless=True, paused=False, num_frames=100):
        super().__init__(output, args.width, args.height, num_frames)

    def end_frame(self):
        # The camera is read once, when the first frame writes the stage.
        if args.eye is not None:
            self.camera.pos, self.camera.target, self.camera.fov = np.array(args.eye), np.array(args.target), args.fov
        super().end_frame()


# The examples build their render models for an OpenGL viewer.
newton.viewer.ViewerGL = Viewer
# The solver's entry for its examples: python -m newton_solver_suturebot.examples <name> <the example's arguments>.
sys.argv = ["newton_solver_suturebot.examples", args.example, *example_args, "--viewer", "gl", "--headless"]
runpy.run_module("newton_solver_suturebot.examples", run_name="__main__")
