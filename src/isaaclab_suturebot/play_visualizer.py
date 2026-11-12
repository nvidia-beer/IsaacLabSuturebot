"""Optional native GL view; imported only when interactive playback launches."""

from isaaclab_visualizers.newton.newton_visualizer import NewtonGLVisualizer, NewtonViewerGL

from isaaclab_suturebot.playback import InspectionControls


class InspectionViewer(InspectionControls, NewtonViewerGL):
    """Hide manual reset controls and discard any native reset request."""

    def _patch_image_logger(self):
        """Keep Newton 1.8's native image callback; inspection has no streaming panel.

        Isaac Lab's streaming patch replaces ``draw(ui, sidebar_width_px=...)``
        with an older zero-argument closure. Even with streaming disabled, that
        closure breaks every GL frame. Skipping the optional patch preserves the
        installed Newton callback and does not modify either shared package.
        """


class InspectionVisualizer(NewtonGLVisualizer):
    # Training may continue without a viewer; this inspection command must not.
    _disable_viewer_on_step_exception = True

    def step(self, dt):
        viewer = self._viewer
        super().step(dt)
        if viewer is not None and self._viewer is None and not self._is_closed:
            raise RuntimeError("Interactive viewport failed; see the preceding viewer traceback")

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
