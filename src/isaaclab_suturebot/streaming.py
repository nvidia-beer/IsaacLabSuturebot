"""The visualizers' frames in the browser: an ovstream WebRTC server fed each rendered frame, and a page server of
ovstream's example browser client.

The Docker image holds that client and names its directory in ``SUTUREBOT_STREAM_CLIENT``. Where it is set, the first
frame that a visualizer renders starts the stream; a run without a visualizer renders no frame and starts nothing.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import http.server
import os
import threading

import numpy as np
import torch
import warp as wp

PAGE_PORT = 8090
SIGNAL_PORT = 49100


class BrowserStream:
    """An ovstream WebRTC server of RGB frames of one size, and the page of the browser client in ``client``."""

    def __init__(self, client: str, width: int, height: int, device: torch.device):
        import ovstream

        self.device = device
        with torch.cuda.device(device):
            ovstream.initialize()
            self.server = ovstream.Server(ovstream.ServerType.WEBRTC)
            self.server.start(
                ovstream.ServerConfig(
                    width=width,
                    height=height,
                    target_fps=30,
                    video_input=ovstream.VideoInput.CUDA,
                    webrtc_signal_port=SIGNAL_PORT,
                )
            )
        self.bgra = torch.full((height, width, 4), 255, dtype=torch.uint8, device=device)
        self.event = torch.cuda.Event()
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=client)
        self.httpd = http.server.ThreadingHTTPServer(("0.0.0.0", PAGE_PORT), handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        atexit.register(self.close)
        print(f"Open http://localhost:{PAGE_PORT} and connect to port {SIGNAL_PORT}.", flush=True)

    def publish(self, rgb: torch.Tensor) -> None:
        """Stream the frame ``rgb`` (height, width, 3) of uint8 on the stream's device."""
        import ovstream

        with torch.cuda.device(self.device):
            self.bgra[..., :3] = rgb.flip(-1)
            stream = torch.cuda.current_stream(self.device)
            self.event.record(stream)
            frame = ovstream.VideoFrame.from_cuda_array(
                self.bgra, sync=ovstream.CudaSync(stream=stream.cuda_stream, wait_event=self.event.cuda_event)
            )
            # Refused while no browser is connected.
            with contextlib.suppress(ovstream.OvstreamError):
                self.server.stream_video(frame)

    def close(self) -> None:
        import ovstream

        self.httpd.shutdown()
        self.httpd.server_close()
        self.server.stop()
        ovstream.shutdown()


def stream_visualizer(sim) -> None:
    """With ``SUTUREBOT_STREAM_CLIENT`` set, stream every frame of the first visualizer of ``sim`` to the browser."""
    client = os.environ.get("SUTUREBOT_STREAM_CLIENT")
    if not client:
        return
    stream = None

    def publish(_) -> None:
        nonlocal stream
        if not sim.visualizers:
            return
        frame = sim.visualizers[0].render_rgb_array()
        if frame is None:
            return
        rgb = wp.to_torch(frame) if isinstance(frame, wp.array) else torch.from_numpy(np.ascontiguousarray(frame))
        if stream is None:
            stream = BrowserStream(client, rgb.shape[1], rgb.shape[0], torch.device(sim.device))
        stream.publish(rgb.to(stream.device))

    sim.add_render_callback("browser_stream", publish)
