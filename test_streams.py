"""
test_streams.py
───────────────
RTSP stream viewer for pipeline testing.
No inference. No OpenCV. No imshow.

Reads camera config from cameras.json.
Displays each stream in its own native window via GStreamer autovideosink.
Uses the same decode chain as the production pipeline (nvh265dec, NVDEC).

Visualization:
  autovideosink   → GStreamer picks best sink for platform
                    Windows: d3dvideosink (Direct3D, native)
                    Linux:   xvimagesink / glimagesink
  textoverlay     → camera name + fps burned into frame
  fpsdisplaysink  → wraps autovideosink, logs FPS every second to terminal

Usage:
  python test_streams.py                      # uses cameras.json in same dir
  python test_streams.py --config path/to/cameras.json
  python test_streams.py --camera 0           # single camera by id
  python test_streams.py --list               # list cameras in config

Reconnect:
  Each stream reconnects independently with exponential backoff.
  Lost streams show a black window with "RECONNECTING..." overlay.

Author: Tanvir Tasbassum · TDI
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import signal
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

import gi
gi.require_version("Gst",      "1.0")
gi.require_version("GstVideo", "1.0")
gi.require_version("GLib",     "2.0")
from gi.repository import Gst, GLib

Gst.init(None)

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("TestStreams")


# ─────────────────────────────────────────────────────────────────────────────
# Camera config (loaded from JSON)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CameraConfig:
    camera_id:  int
    name:       str
    rtsp_url:   str
    width:      int   = 1280
    height:     int   = 720
    fps:        int   = 20
    protocols:  str   = "tcp"
    latency_ms: int   = 0

    @classmethod
    def from_dict(cls, d: dict) -> CameraConfig:
        return cls(
            camera_id  = d["camera_id"],
            name       = d.get("name", f"Camera {d['camera_id']}"),
            rtsp_url   = d["rtsp_url"],
            width      = d.get("width",      1280),
            height     = d.get("height",     720),
            fps        = d.get("fps",        20),
            protocols  = d.get("protocols",  "tcp"),
            latency_ms = d.get("latency_ms", 0),
        )


def load_cameras(config_path: str) -> list[CameraConfig]:
    path = pathlib.Path(config_path)
    if not path.exists():
        log.error(f"Config file not found: {config_path}")
        sys.exit(1)
    with open(path) as f:
        data = json.load(f)
    cameras = [CameraConfig.from_dict(c) for c in data["cameras"]]
    log.info(f"Loaded {len(cameras)} camera(s) from {config_path}")
    return cameras


# ─────────────────────────────────────────────────────────────────────────────
# Stream statistics (per camera, for terminal display)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StreamStats:
    camera_id:    int
    name:         str
    connected:    bool  = False
    frame_count:  int   = 0
    drop_count:   int   = 0
    fps:          float = 0.0
    reconnects:   int   = 0
    last_error:   str   = ""

    def to_line(self) -> str:
        status = "✓ LIVE" if self.connected else "✗ LOST"
        return (
            f"  [{self.camera_id}] {self.name:<20s} "
            f"{status}  "
            f"fps={self.fps:5.1f}  "
            f"frames={self.frame_count:8d}  "
            f"drops={self.drop_count:5d}  "
            f"reconnects={self.reconnects}"
        )


class StatsDisplay(threading.Thread):
    """
    Prints a live stats table to the terminal every second.
    Overwrites previous output in-place using ANSI escape codes.
    Falls back to plain log lines on Windows if ANSI is unavailable.
    """

    ANSI = sys.platform != "win32" or os.environ.get("TERM")

    def __init__(self, stats: dict[int, StreamStats]):
        super().__init__(name="stats-display", daemon=True)
        self._stats   = stats
        self._running = False
        self._lines   = 0

    def run(self) -> None:
        self._running = True
        while self._running:
            time.sleep(1.0)
            self._render()

    def _render(self) -> None:
        lines = ["", "─── RTSP Stream Monitor ─────────────────────────────────────"]
        for s in sorted(self._stats.values(), key=lambda x: x.camera_id):
            lines.append(s.to_line())
        lines.append("─────────────────────────────────────────────────────────────")
        lines.append("  Ctrl+C to stop")

        if self.ANSI and self._lines > 0:
            # Move cursor up and overwrite
            sys.stdout.write(f"\033[{self._lines}A")

        for line in lines:
            sys.stdout.write(f"{line}\n")
        sys.stdout.flush()
        self._lines = len(lines)

    def stop(self) -> None:
        self._running = False


# ─────────────────────────────────────────────────────────────────────────────
# Per-Camera GStreamer Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class TestCameraPipeline:
    """
    Single RTSP stream → decode → display.

    Pipeline:
      rtspsrc → rtph265depay → h265parse → nvh265dec
      → nvvidconv (GPU color convert, no resize)
      → textoverlay (camera name + stats)
      → fpsdisplaysink → autovideosink

    fpsdisplaysink wraps the real sink and measures actual render FPS.
    autovideosink picks the best native sink for the platform.

    Requires NVDEC hardware decode via nvh265dec.
    """

    BASE_BACKOFF_S = 2.0
    MAX_BACKOFF_S  = 30.0

    def __init__(self, cfg: CameraConfig, stats: StreamStats):
        self.cfg      = cfg
        self.stats    = stats

        self._pipeline: Optional[Gst.Pipeline] = None
        self._loop:     Optional[GLib.MainLoop] = None
        self._thread:   Optional[threading.Thread] = None
        self._running   = False
        self._backoff   = self.BASE_BACKOFF_S
        self._t_last_fps = time.monotonic()
        self._fps_frames  = 0

    def _ensure_decoder_available(self) -> None:
        factory = Gst.ElementFactory.find("nvh265dec")
        if factory is None:
            raise RuntimeError(
                "Required decoder 'nvh265dec' was not found in the active "
                "GStreamer registry."
            )

    def _decoder_launch_props(self) -> str:
        factory = Gst.ElementFactory.find("nvh265dec")
        if factory is None:
            return ""

        decoder = factory.create(None)
        if decoder is None:
            return ""

        prop_names = {pspec.name for pspec in decoder.list_properties()}
        props: list[str] = []

        if "gpu-id" in prop_names:
            props.append("gpu-id=0")
        elif "cuda-device-id" in prop_names:
            props.append("cuda-device-id=0")

        if "num-extra-surfaces" in prop_names:
            props.append("num-extra-surfaces=2")

        if "max-display-delay" in prop_names:
            props.append("max-display-delay=0")

        return f" {' '.join(props)}" if props else ""

    def _sink_name(self) -> str:
        return f"gpu_sink_{self.cfg.camera_id}"

    def _log_negotiated_caps(self) -> None:
        if self._pipeline is None:
            return
        sink = self._pipeline.get_by_name(self._sink_name())
        if sink is None:
            return
        sink_pad = sink.get_static_pad("sink")
        if sink_pad is None:
            return
        caps = sink_pad.get_current_caps()
        if caps is not None:
            log.info(f"[Cam {self.cfg.camera_id}] Negotiated sink caps: {caps}")

    def _on_new_sample(self, sink) -> Gst.FlowReturn:
        sample = sink.emit("pull-sample")
        if sample is None:
            log.warning(f"[Cam {self.cfg.camera_id}] pull-sample returned no sample")
            return Gst.FlowReturn.ERROR

        buffer = sample.get_buffer()
        if buffer is None or buffer.n_memory() == 0:
            log.info(f"[Cam {self.cfg.camera_id}] frame received (no buffer memory)")
            return Gst.FlowReturn.OK

        mem = buffer.peek_memory(0)
        mem_type = "unknown"
        if mem is not None:
            try:
                mem_type = mem.get_memory_type()
            except AttributeError:
                mem_type = str(type(mem))

        log.info(f"[Cam {self.cfg.camera_id}] frame received | MEMORY TYPE: {mem_type}")
        return Gst.FlowReturn.OK

    def _build_pipeline_str(self) -> str:
        c = self.cfg

        return (
            f"rtspsrc"
            f"  location={c.rtsp_url}"
            f"  latency={c.latency_ms}"
            f"  protocols={c.protocols}"
            f"  buffer-mode=none"
            f"  do-rtsp-keep-alive=true"
            f"  tcp-timeout=5000000"
            f"  drop-on-latency=true"
            f"  ntp-sync=false"
            f" ! rtph265depay"
            f" ! h265parse"
            f" ! nvh265dec{self._decoder_launch_props()}"
            f" ! video/x-raw(memory:CUDAMemory),format=NV12"
            f" ! cudaconvertscale"
            f" ! video/x-raw(memory:CUDAMemory),format=RGBA,width={c.width},height={c.height}"
            f" ! appsink"
            f"    name={self._sink_name()}"
            f"    emit-signals=true"
            f"    sync=false"
            f"    max-buffers=1"
            f"    drop=true"
        )

    def start(self) -> None:
        self._running = True
        self._thread  = threading.Thread(
            target=self._run_with_reconnect,
            name=f"cam-{self.cfg.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._loop and self._loop.is_running():
            self._loop.quit()
        if self._thread:
            self._thread.join(timeout=5.0)

    def _run_with_reconnect(self) -> None:
        while self._running:
            try:
                self._launch()
                self._backoff = self.BASE_BACKOFF_S
            except Exception:
                log.exception(f"[Cam {self.cfg.camera_id}] Pipeline error")

            if self._running:
                self.stats.connected = False
                self.stats.reconnects += 1
                log.warning(
                    f"[Cam {self.cfg.camera_id}] "
                    f"Reconnecting in {self._backoff:.0f}s ..."
                )
                time.sleep(self._backoff)
                self._backoff = min(self._backoff * 2, self.MAX_BACKOFF_S)

    def _launch(self) -> None:
        self._ensure_decoder_available()
        pstr = self._build_pipeline_str()
        log.info(f"[Cam {self.cfg.camera_id}] Launching (NVDEC)")

        self._pipeline = Gst.parse_launch(pstr)

        sink = self._pipeline.get_by_name(self._sink_name())
        if sink is None:
            raise RuntimeError(
                f"[Cam {self.cfg.camera_id}] appsink '{self._sink_name()}' not found"
            )
        sink.connect("new-sample", self._on_new_sample)

        gst_bus = self._pipeline.get_bus()
        gst_bus.add_signal_watch()
        gst_bus.connect("message", self._on_bus_message)

        self._loop = GLib.MainLoop()
        ret = self._pipeline.set_state(Gst.State.PLAYING)

        if ret == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError(
                f"[Cam {self.cfg.camera_id}] Failed to set pipeline PLAYING"
            )

        self._log_negotiated_caps()
        self.stats.connected = True
        log.info(f"[Cam {self.cfg.camera_id}] Stream live: {self.cfg.name}")

        self._loop.run()   # blocks until EOS or ERROR

        self._pipeline.set_state(Gst.State.NULL)
        self.stats.connected = False
        self._pipeline = None

    def _on_bus_message(self, gst_bus: Gst.Bus, msg: Gst.Message) -> None:
        t = msg.type
        if t == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            self.stats.last_error = str(err)
            log.error(
                f"[Cam {self.cfg.camera_id}] "
                f"GST ERROR: {err}\n  debug: {dbg}"
            )
            if self._loop:
                self._loop.quit()

        elif t == Gst.MessageType.EOS:
            log.warning(f"[Cam {self.cfg.camera_id}] EOS received")
            if self._loop:
                self._loop.quit()

        elif t == Gst.MessageType.WARNING:
            warn, _ = msg.parse_warning()
            log.warning(f"[Cam {self.cfg.camera_id}] GST WARN: {warn}")

        elif t == Gst.MessageType.ELEMENT:
            # Some sinks post element messages on resolution change etc.
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Application
# ─────────────────────────────────────────────────────────────────────────────

class StreamViewer:
    """
    Loads cameras.json, launches one pipeline per camera,
    displays live stats in terminal.
    """

    def __init__(self, cameras: list[CameraConfig]):
        self._cameras   = cameras
        self._stats:    dict[int, StreamStats] = {}
        self._pipelines: list[TestCameraPipeline] = []
        self._display:  Optional[StatsDisplay] = None

    def start(self) -> None:
        log.info(f"Starting viewer: {len(self._cameras)} camera(s)")

        for cam in self._cameras:
            stats = StreamStats(camera_id=cam.camera_id, name=cam.name)
            self._stats[cam.camera_id] = stats
            pipe = TestCameraPipeline(cfg=cam, stats=stats)
            self._pipelines.append(pipe)

        # Start stats display first so terminal is ready
        self._display = StatsDisplay(self._stats)
        self._display.start()

        # Stagger pipeline starts slightly to avoid simultaneous NVDEC init
        for i, pipe in enumerate(self._pipelines):
            pipe.start()
            if i < len(self._pipelines) - 1:
                time.sleep(0.3)   # 300ms stagger per camera

        log.info("All streams launched. Windows should appear shortly.")

    def stop(self) -> None:
        log.info("Stopping viewer ...")
        for pipe in self._pipelines:
            pipe.stop()
        if self._display:
            self._display.stop()
        log.info("Viewer stopped.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RTSP stream viewer — no inference, GStreamer native display",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_streams.py
  python test_streams.py --config /path/to/cameras.json
  python test_streams.py --camera 0
  python test_streams.py --list
        """,
    )
    parser.add_argument(
        "--config",
        default="cameras.json",
        help="Path to cameras.json (default: cameras.json in current dir)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Only launch a single camera by camera_id",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List cameras in config and exit",
    )
    return parser.parse_args()


def main() -> None:
    args   = parse_args()
    cameras = load_cameras(args.config)

    if args.list:
        print(f"\nCameras in {args.config}:")
        for c in cameras:
            print(f"  [{c.camera_id}] {c.name:<20s}  {c.rtsp_url}")
        print()
        sys.exit(0)

    if args.camera is not None:
        cameras = [c for c in cameras if c.camera_id == args.camera]
        if not cameras:
            log.error(f"No camera with id={args.camera} found in config")
            sys.exit(1)

    viewer = StreamViewer(cameras)
    viewer.start()

    stop_event = threading.Event()
    signal.signal(signal.SIGINT,  lambda *_: stop_event.set())
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    stop_event.wait()

    viewer.stop()
    sys.exit(0)


if __name__ == "__main__":
    main()
