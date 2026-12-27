"""Opt-in low-latency post-auth speech (``speech.realtime: "on"``; default off).

Speech stays a pipe: Hermes writes every reply through the unchanged bridge, every spoken text has passed
``GuardedSynthesizer``, and providers receive only that text (TTS) or post-gate caller audio (STT). Nothing
here imports the bridge, the store, the verifier or a transport. Importing this package imports no vendor
module and opens no connection.
"""

from .scope import RealtimeMetrics, RealtimeScope
from .stt import DecoupledRecognizer
from .tts import StreamBounds, StreamingSynthesizer, split_segments

__all__ = ["DecoupledRecognizer", "RealtimeMetrics", "RealtimeScope", "StreamBounds", "StreamingSynthesizer",
           "split_segments"]
