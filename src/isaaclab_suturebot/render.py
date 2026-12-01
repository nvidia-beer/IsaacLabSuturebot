"""Path-traced frames of the suture scenes (OVRTX), lit as an endoscope lights its view.

A stage holds what is drawn, bound to the MDL materials of ``assets/materials.usda``, and the endoscope's camera with
the lamp and the render product of ``assets/endoscope.usda``. ``open_model_stage`` writes a Newton model as a stage:
each body's visible meshes under an Xform of the body, its static meshes, its visible triangles over its particles
(one mesh for each material, the pad's joined by its resting meshes) and, if asked, a curve for a thread that the model
does not hold.
``open_recording_stage`` writes one over the scene of a dVRK recording, whose bodies and cameras its motion poses.
Both open their stage in OVRTX: each frame, ``StageRenderer`` writes the poses of the stage's Xforms and the points of
its meshes and renders the camera.
``ViewerOvrtx`` is a Newton viewer that saves each frame of an example rendered so.
"""

from __future__ import annotations

import math
from pathlib import Path

import newton
import numpy as np
import torch
import warp as wp

from isaaclab_suturebot.display import PAD_COLOR, THREAD_COLOR

ASSETS = Path(__file__).parent / "assets"
MATERIALS, ENDOSCOPE = ASSETS / "materials.usda", ASSETS / "endoscope.usda"
SHAFT_TIP_M = 0.012
"""Length of the metal tip of a tool's black shaft [m], from the groove that ends its tube (dVRK instruments)."""
CAMERA, THREAD = "/World/Endoscope", "/World/Thread"
PRODUCT, LDR_COLOR = "/Render/Endoscope", "/Render/Vars/LdrColor"


@wp.kernel
def _body_matrices(
    body_q: wp.array(dtype=wp.transform), bodies: wp.array(dtype=wp.int32), matrices: wp.array(dtype=wp.mat44d)
):
    index = wp.tid()
    # USD transforms row vectors: the transpose of Warp's matrix.
    matrices[index] = wp.mat44d(wp.transpose(wp.transform_to_matrix(body_q[bodies[index]])))


def _look(color) -> str:
    """The material of what the examples draw in ``color`` (sRGB): the tissue, the thread, black plastic or a metal."""
    for look, reference in (("Pad", PAD_COLOR), ("Thread", THREAD_COLOR)):
        if np.allclose(color, reference, atol=0.02):
            return look
    return "Shaft" if max(color) < 0.1 else "Nickel"


def _matrix(transform):
    """The USD matrix of a Newton transform (position, quaternion xyzw)."""
    from pxr import Gf

    x, y, z, w = map(float, transform[3:7])
    return Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Quatd(w, x, y, z)), Gf.Vec3d(*map(float, transform[:3])))


def _look_at(eye: np.ndarray, target: np.ndarray):
    """A camera at ``eye`` looking at ``target``, z up. A USD camera looks along its -z with its y up."""
    from pxr import Gf

    back = (eye - target) / np.linalg.norm(eye - target)
    right = np.cross((0.0, 0.0, 1.0), back)
    right /= np.linalg.norm(right)
    rows = (np.r_[right, 0], np.r_[np.cross(back, right), 0], np.r_[back, 0], np.r_[eye, 1])
    return Gf.Matrix4d(np.vstack(rows).tolist())


def _mesh(stage, path: str, vertices, triangles, normals=None):
    from pxr import UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices, dtype=np.float32)))
    triangles = np.asarray(triangles, dtype=np.int32).reshape(-1)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles) // 3, 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles))
    if normals is not None:
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    return mesh


def _join(meshes) -> tuple[np.ndarray, np.ndarray]:
    """The points and triangles of one mesh of ``meshes`` (points, triangles), smooth across their seams: a vertex at
    the position of an earlier mesh's vertex is that vertex. One mesh's vertices at one position, a cut's lips, stay
    apart."""
    points = np.concatenate([vertices for vertices, _ in meshes]).astype(np.float32)
    starts = np.cumsum([0] + [len(vertices) for vertices, _ in meshes])
    owner = np.repeat(np.arange(len(meshes)), np.diff(starts))
    _, first, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    first = first[inverse.ravel()]
    index = np.where(owner[first] < owner, first, np.arange(len(points)))
    triangles = np.concatenate(
        [index[np.reshape(t, (-1, 3)) + s] for (_, t), s in zip(meshes, starts[:-1], strict=True)]
    )
    return points, triangles


def _bind(stage, prim, look: str) -> None:
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material.Get(stage, f"/World/Looks/{look}"))


def _dress(stage, mesh, look: str) -> None:
    """Bind ``mesh`` to the material ``look``: the pad smooth and with its texture coordinates, a black tube with its
    metal tip.

    At RTX's default refinement level, a subdivision surface is not refined but shaded smooth, with the normals that
    RTX computes as the pad deforms. The pad's texture coordinates are its positions from above [m], which its material
    scales, so that its normal map moves with the tissue. A tube is a mesh far longer along its z than across it, a
    tool's shaft whose distal end is its largest z.
    """
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh(mesh)
    points = np.asarray(mesh.GetPointsAttr().Get())
    _bind(stage, mesh.GetPrim(), look)
    if look == "Pad":
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.catmullClark)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(points[:, :2].astype(np.float32)))
    extent = np.ptp(points, axis=0)
    if look == "Shaft" and extent[2] > 10 * extent[:2].max():
        distal = points[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), 2] > points[:, 2].max() - SHAFT_TIP_M
        starts = np.cumsum(np.r_[0, mesh.GetFaceVertexCountsAttr().Get()])[:-1]
        faces = np.flatnonzero(np.logical_and.reduceat(distal, starts)).astype(np.int32)
        tip = UsdShade.MaterialBindingAPI(mesh).CreateMaterialBindSubset("Tip", Vt.IntArray.FromNumpy(faces))
        _bind(stage, tip.GetPrim(), "Nickel")


def _new_stage(path: Path, layers=()):
    """A stage over the materials, the endoscope and ``layers``, with ``/World`` defined for their prims."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().subLayerPaths = [str(MATERIALS), str(ENDOSCOPE), *map(str, layers)]
    UsdGeom.Xform.Define(stage, "/World")
    return stage


def _add_endoscope(stage, camera: str, lamp: str, width: int, height: int, device) -> None:
    """Light the scene with the ``lamp`` of the endoscope ``camera``, and render that camera's ``width`` x ``height``
    frames on ``device``."""
    from pxr import Gf, Sdf, UsdRender

    stage.DefinePrim(f"{camera}/Lamp").GetReferences().AddInternalReference(lamp)
    product = UsdRender.Product(stage.GetPrimAtPath(PRODUCT))
    product.CreateCameraRel().SetTargets([camera])
    product.CreateResolutionAttr(Gf.Vec2i(width, height))
    product.GetPrim().CreateAttribute("deviceIds", Sdf.ValueTypeNames.UIntArray, custom=False).Set(
        [wp.get_device(device).ordinal]
    )
    stage.GetRootLayer().Save()


def open_model_stage(
    path: Path,
    model: newton.Model,
    state: newton.State,
    eye,
    target,
    fov_deg: float,
    width: int,
    height: int,
    thread_samples: int = 0,
    thread_radius: float = 0.0,
) -> StageRenderer:
    """Write ``model`` as it is in ``state`` to the stage ``path`` and open it.

    The camera looks from ``eye`` towards ``target`` [m] with a vertical field of view of ``fov_deg``; the frames are
    ``width`` x ``height``. A thread of ``thread_samples`` points and ``thread_radius`` [m] is drawn as a curve.
    """
    from pxr import Gf, UsdGeom, Vt

    stage = _new_stage(path)
    flags, kinds = model.shape_flags.numpy(), model.shape_type.numpy()
    shapes = np.flatnonzero((flags & int(newton.ShapeFlags.VISIBLE) != 0) & (kinds == int(newton.GeoType.MESH)))
    shape_body, shape_color = model.shape_body.numpy(), model.shape_color.numpy()
    shape_transform, shape_scale = model.shape_transform.numpy(), model.shape_scale.numpy()
    bodies = np.unique(shape_body[shapes][shape_body[shapes] >= 0])
    xforms = [f"/World/Bodies/body_{body}" for body in bodies]
    body_q = state.body_q.numpy()
    for body, xform in zip(bodies, xforms, strict=True):
        UsdGeom.Xform.Define(stage, xform).AddTransformOp().Set(_matrix(body_q[body]))
    resting = []
    for shape in shapes:
        body, source, look = shape_body[shape], model.shape_source[shape], _look(shape_color[shape])
        if body < 0 and look == "Pad":
            vertices = np.c_[source.vertices * shape_scale[shape], np.ones(len(source.vertices))]
            resting.append((vertices @ np.array(_matrix(shape_transform[shape]))[:, :3], source.indices))
            continue
        parent = f"/World/Bodies/body_{body}" if body >= 0 else "/World/Static"
        mesh = _mesh(stage, f"{parent}/shape_{shape}", source.vertices, source.indices, source.normals)
        mesh.AddTransformOp().Set(_matrix(shape_transform[shape]))
        mesh.AddScaleOp().Set(Gf.Vec3f(*map(float, shape_scale[shape])))
        _dress(stage, mesh, look)

    # The deforming surfaces: each material's visible triangles over all of the particles. The pad's resting meshes
    # join its surface after the particles, so that the pad is one surface.
    triangles = model.tri_indices.numpy() if model.tri_count else np.zeros((0, 3), np.int32)
    colors = model.tri_color.numpy() if model.tri_color is not None else np.tile(PAD_COLOR, (len(triangles), 1))
    shown = model.tri_opacity.numpy() > 0 if model.tri_opacity is not None else np.ones(len(triangles), bool)
    looks = np.array([_look(color) for color in colors], dtype=str)
    particles = state.particle_q.numpy() if model.particle_count else np.zeros((0, 3), np.float32)
    surfaces = {}
    for look in sorted(set(looks[shown]) | ({"Pad"} if resting else set())):
        meshes = [(particles, triangles[shown & (looks == look)])] + (resting if look == "Pad" else [])
        points, faces = _join(meshes)
        surfaces[f"/World/Surfaces/{look}"] = points
        _dress(stage, _mesh(stage, f"/World/Surfaces/{look}", points, faces), look)
    if thread_samples:
        curve = UsdGeom.BasisCurves.Define(stage, THREAD)
        curve.CreateTypeAttr(UsdGeom.Tokens.linear)
        curve.CreateCurveVertexCountsAttr([thread_samples])
        curve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.zeros((thread_samples, 3), dtype=np.float32)))
        curve.CreateWidthsAttr(Vt.FloatArray([2 * thread_radius]))
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        _bind(stage, curve.GetPrim(), "Thread")

    camera = UsdGeom.Camera.Define(stage, CAMERA)
    aperture = 20.955
    camera.CreateFocalLengthAttr(aperture / (2 * math.tan(math.radians(fov_deg) / 2)))
    camera.CreateVerticalApertureAttr(aperture)
    camera.CreateHorizontalApertureAttr(aperture * width / height)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.001, 10.0))
    camera.AddTransformOp().Set(_look_at(np.asarray(eye, dtype=float), np.asarray(target, dtype=float)))
    _add_endoscope(stage, CAMERA, "/ViewLamp", width, height, model.device)
    return StageRenderer(path, xforms, bodies, surfaces, thread_samples, model.device)


def open_recording_stage(path: Path, recording, camera: str, width: int, height: int, device) -> StageRenderer:
    """Write the scene of a dVRK ``recording`` seen from its endoscope ``camera`` to the stage ``path`` and open it.

    Its phantom is the pad, its patches drawn as one mesh; its metal parts are nickel and the rest of it, the tools'
    shafts and the fixture, is black. The pose of each of its ``body_paths`` is written each frame. The camera projects
    as its intrinsics ``K`` do.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    stage = _new_stage(path, [recording.scene_path])
    patches = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            bound = str(UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel().GetTargets()[0])
            if "/Phantom/" in bound:
                patches.append(UsdGeom.Mesh(prim))
            else:
                _dress(stage, prim, "Nickel" if "Metal" in bound else "Shaft")
    meshes = []
    for patch in patches:
        world = np.array(patch.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        points = np.asarray(patch.GetPointsAttr().Get(), dtype=np.float64) @ world[:3, :3] + world[3, :3]
        meshes.append((points, np.asarray(patch.GetFaceVertexIndicesAttr().Get())))
        patch.GetPrim().SetActive(False)
    _dress(stage, _mesh(stage, "/World/Pad", *_join(meshes)), "Pad")
    optical = f"/{Sdf.Layer.FindOrOpen(str(recording.scene_path)).defaultPrim}/Cameras/{camera}/OpticalFrame"
    # The principal point from the camera's intrinsics: the scene's aperture offsets have the opposite signs of USD's.
    (_, _, cx), (_, _, cy), _ = recording.cameras[camera]["K"]
    pixels_x, pixels_y = recording.cameras[camera]["image_size"]
    lens = UsdGeom.Camera(stage.GetPrimAtPath(optical))
    lens.GetHorizontalApertureOffsetAttr().Set((pixels_x / 2 - cx) / pixels_x * lens.GetHorizontalApertureAttr().Get())
    lens.GetVerticalApertureOffsetAttr().Set((cy - pixels_y / 2) / pixels_y * lens.GetVerticalApertureAttr().Get())
    _add_endoscope(stage, optical, "/EndoscopeLamp", width, height, device)
    bodies = np.arange(len(recording.body_paths))
    return StageRenderer(path, list(recording.body_paths), bodies, {}, 0, device)


class StageRenderer:
    """OVRTX rendering a stage's camera as its ``xforms`` move with ``body_q[bodies]``, its ``surfaces`` deform with the
    particles and its thread follows its centre line.

    Each surface's points are the particles, then the resting points of its mesh.
    """

    def __init__(
        self, stage: Path, xforms: list[str], bodies, surfaces: dict[str, np.ndarray], thread_samples: int, device
    ):
        import ovrtx

        self.ovrtx, self.device = ovrtx, wp.get_device(device)
        self.renderer = ovrtx.Renderer(
            ovrtx.RendererConfig(active_cuda_gpus=str(self.device.ordinal), log_level="error")
        )
        self.renderer.open_usd(str(stage))
        self.renderer.write_attribute(xforms, "omni:resetXformStack", np.full(len(xforms), True))
        self.poses = self.renderer.bind_attribute(xforms, "omni:xform", semantic=ovrtx.Semantic.XFORM_MAT4x4)
        self.surfaces = [wp.array(points, dtype=wp.vec3f, device=self.device) for points in surfaces.values()]
        meshes = list(surfaces) + [THREAD] * bool(thread_samples)
        self.points = None
        if meshes:
            self.points = self.renderer.bind_array_attribute(
                meshes, "points", dtype=np.float32, shape=(3,), prim_mode=ovrtx.PrimMode.MUST_EXIST
            )
        self.bodies = wp.array(bodies, dtype=wp.int32, device=self.device)
        # OVRTX reads GPU buffers on the stream after the write returns, so they outlive it.
        self.matrices = wp.empty(len(xforms), dtype=wp.mat44d, device=self.device)
        self.thread = wp.empty(thread_samples, dtype=wp.vec3f, device=self.device) if thread_samples else None

    def render(self, body_q: wp.array, particle_q: wp.array | None = None, thread=None) -> torch.Tensor:
        """The frame (height, width, 3) of uint8 on the GPU, the thread's centre line at ``thread`` (samples, 3) [m]."""
        wp.launch(_body_matrices, len(self.bodies), inputs=[body_q, self.bodies, self.matrices], device=self.device)
        stream = {"data_access": self.ovrtx.DataAccess.ASYNC, "cuda_stream": self.device.stream.cuda_stream or 1}
        self.poses.write(self.matrices, **stream)
        if self.points is not None:
            for surface in self.surfaces:
                wp.copy(surface, particle_q, count=len(particle_q))
            points = list(self.surfaces)
            if self.thread is not None:
                self.thread.assign(np.asarray(thread, dtype=np.float32))
                points.append(self.thread)
            self.points.write(points, **stream)
        # The step's outputs own its frames: they are held until the frame is copied.
        outputs = self.renderer.step(render_products={PRODUCT}, delta_time=1.0 / 60.0)
        mapping = outputs[PRODUCT].frames[0].render_vars[LDR_COLOR].map(device=self.ovrtx.Device.CUDA)
        try:
            return wp.to_torch(wp.from_dlpack(mapping))[..., :3].clone()
        finally:
            mapping.unmap()

    def close(self) -> None:
        self.poses.unbind()
        if self.points is not None:
            self.points.unbind()
        self.renderer.destroy()


class _Camera:
    """What the examples set of a viewer's camera: its vertical field of view [deg], position and target [m]."""

    def __init__(self):
        self.fov, self.pos, self.target = 50.0, np.zeros(3), np.array((0.0, 0.0, -1.0))

    def look_at(self, target) -> None:
        self.target = np.array(tuple(target), dtype=float)


class ViewerOvrtx(newton.viewer.ViewerNull):
    """A Newton viewer that path-traces each frame of an example's model and saves it as ``output/NNNNN.png``.

    The frames are seen from the position the example sets (``set_camera``) towards the target it sets
    (``camera.look_at``); the pitch and yaw of ``set_camera`` are not read. The first frame writes the stage,
    ``output/stage.usda``.
    """

    def __init__(self, output: Path, width: int, height: int, num_frames: int = 1000):
        super().__init__(num_frames=num_frames)
        self.output, self.width, self.height = Path(output), width, height
        self.output.mkdir(parents=True, exist_ok=True)
        self.camera, self.state, self.renderer = _Camera(), None, None

    def set_camera(self, pos, pitch=None, yaw=None) -> None:
        self.camera.pos = np.array(tuple(pos), dtype=float)

    def log_state(self, state: newton.State) -> None:
        self.state = state

    def end_frame(self) -> None:
        from PIL import Image

        if self.state is not None:
            if self.renderer is None:
                eye, target, fov = self.camera.pos, self.camera.target, self.camera.fov
                stage = self.output / "stage.usda"
                self.renderer = open_model_stage(
                    stage, self.model, self.state, eye, target, fov, self.width, self.height
                )
            frame = self.renderer.render(self.state.body_q, self.state.particle_q)
            Image.fromarray(frame.cpu().numpy()).save(self.output / f"{self.frame_count:05d}.png")
        super().end_frame()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
