"""What the visualizers draw of a suture world: the whole pad, the tools' CAD and the thread, as the solver's examples
draw them, and the task's target entry and exit.

The model of a world holds what the solver steps: the simulated region of the pad and the collision shapes of the tools.
The collision shapes are left to the viewer's "Show Collision". The rest of the pad and the CAD of the tools are added
as shapes without collision, which the rigid model leaves out (MuJoCo Warp skips them) and the solver never reads. The
thread is the solver's own, not in the model: markers draw it from the observed centre line. Markers draw the targets.
"""

from __future__ import annotations

import newton
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

# The pad's and the thread's colours in the solver's examples (sRGB).
PAD_COLOR = (0.86, 0.48, 0.40)
THREAD_COLOR = (0.19, 0.09, 0.29)
# The paper's point labels: the insertion blue, the exit green (sRGB).
ENTRY_COLOR = (0.10, 0.30, 1.00)
EXIT_COLOR = (0.10, 0.80, 0.20)

_VISUAL = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)


def add_display(builder: newton.ModelBuilder, world) -> None:
    """Make ``builder``, which holds the suture world ``world``, look as the examples draw that world."""
    for shape, flags in enumerate(builder.shape_flags):
        if flags & int(newton.ShapeFlags.COLLIDE_SHAPES):
            builder.shape_flags[shape] = flags & ~int(newton.ShapeFlags.VISIBLE)
    # The region's faces at its cut interfaces lie inside the pad: as in the examples, only its outer faces are drawn.
    outer = np.isin(_keys(builder.tri_indices), _keys(world.selection.exterior_surface_triangles))
    builder.tri_color = [PAD_COLOR] * len(builder.tri_color)
    builder.tri_opacity = outer.astype(float).tolist()
    builder.add_shape_mesh(-1, mesh=_resting_pad(world), cfg=_VISUAL, label="pad")
    # The CAD of each tool, each part on the body that moves it.
    for body, mesh in world.tool_parts(builder.body_count):
        builder.add_shape_mesh(body, mesh=mesh, cfg=_VISUAL)


def _keys(triangles) -> np.ndarray:
    """One integer per triangle, whatever the order of its vertices."""
    triangles = np.sort(np.asarray(triangles, dtype=np.int64), axis=1)
    return (triangles[:, 0] << 42) | (triangles[:, 1] << 21) | triangles[:, 2]


def _resting_pad(world) -> newton.Mesh:
    """The surface of the pad without the faces of the simulated region, which the model draws and deforms itself.

    The simulated region is held at its cut interfaces and the pad's underside, so no other face of the pad moves.
    """
    reference, selection = world.reference, world.selection
    active = np.searchsorted(reference.global_vertex_indices, selection.global_vertex_indices)
    triangles = reference.exterior_surface_triangles
    resting = ~np.isin(_keys(triangles), _keys(active[selection.exterior_surface_triangles]))
    vertices, indices = np.unique(triangles[resting], return_inverse=True)
    return newton.Mesh(
        reference.vertices[vertices].astype(np.float32),
        indices.astype(np.int32),
        color=PAD_COLOR,
        compute_inertia=False,
    )


def thread_markers(radius: float) -> VisualizationMarkers:
    """Markers for a thread of ``radius`` [m]: a cylinder of unit length, stretched along each segment."""
    segment = sim_utils.CylinderCfg(
        radius=radius, height=1.0, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=THREAD_COLOR)
    )
    return VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/Thread", markers={"segment": segment}))


def draw_thread(markers: VisualizationMarkers, points: torch.Tensor) -> None:
    """Draw the centre lines ``points`` (threads, samples, 3) [m] as a tube of cylinders from sample to sample."""
    start, end = points[:, :-1].reshape(-1, 3), points[:, 1:].reshape(-1, 3)
    axis = end - start
    length = axis.norm(dim=-1, keepdim=True)
    # A cylinder is the same either way along its axis; pointing it up keeps the turn from z onto it defined.
    axis = torch.where(axis[:, 2:] < 0, -axis, axis) / length
    turn = torch.stack((-axis[:, 1], axis[:, 0], torch.zeros_like(length[:, 0]), 1 + axis[:, 2]), dim=-1)
    scales = torch.cat((torch.ones_like(length), torch.ones_like(length), length), dim=-1)
    markers.visualize((start + end) / 2, turn / turn.norm(dim=-1, keepdim=True), scales)


def stitch_markers(radius: float = 0.0004) -> VisualizationMarkers:
    """Markers for target entries and exits: spheres of ``radius`` [m]."""
    spheres = {
        name: sim_utils.SphereCfg(radius=radius, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
        for name, color in (("entry", ENTRY_COLOR), ("exit", EXIT_COLOR))
    }
    return VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/Stitch", markers=spheres))


def draw_stitch(markers: VisualizationMarkers, points: torch.Tensor) -> None:
    """Draw the target entry and exit ``points`` (worlds, 2, 3) [m]."""
    kinds = torch.arange(2, device=points.device).repeat(len(points))
    markers.visualize(points.flatten(0, 1), marker_indices=kinds)
