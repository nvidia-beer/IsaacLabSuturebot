"""Optional native GL view; imported only when interactive playback launches."""

from isaaclab_visualizers.newton.newton_visualizer import NewtonGLVisualizer, NewtonViewerGL

from isaaclab_suturebot.playback import InspectionControls


class InspectionViewer(InspectionControls, NewtonViewerGL):
    """Hide manual reset controls and discard any native reset request."""


class InspectionVisualizer(NewtonGLVisualizer):
    def _create_viewer(self, runtime_headless, metadata):
        if runtime_headless:
            raise RuntimeError("Interactive playback requires a working desktop display")
        return InspectionViewer(
            width=self.cfg.window_width,
            height=self.cfg.window_height,
            headless=False,
            metadata=metadata,
            update_frequency=1,
        )
