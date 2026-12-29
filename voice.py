"""The voice orb: a hands-free microphone and speaker for the page.

The browser half lives in voice_orb/. This module passes recordings to Python and
hands spoken sentences back.
"""

from __future__ import annotations

import base64
import binascii
import functools
import html
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).parent / "voice_orb"
MAX_AUDIO_BYTES = 3_000_000


@functools.cache
def _orb():
    return st.components.v2.component(
        "voice_orb",
        html=(ASSETS / "orb.html").read_text(encoding="utf-8"),
        css=(ASSETS / "orb.css").read_text(encoding="utf-8"),
        js=(ASSETS / "orb.js").read_text(encoding="utf-8"),
    )


def listen() -> bytes | None:
    """Show the orb. Returns a WAV recording on the run after someone speaks."""
    result = _orb()(key="voice_orb", on_speech_change=lambda: None)
    speech = result.speech
    if not isinstance(speech, str) or len(speech) > MAX_AUDIO_BYTES * 4 // 3:
        return None
    try:
        return base64.b64decode(speech, validate=True)
    except (binascii.Error, ValueError):
        return None


class Reply:
    """Sends one spoken reply to the orb, sentence by sentence."""

    def __init__(self, turn: int) -> None:
        self.turn = turn
        self.clips: list[bytes] = []
        self._box = st.container(key="voice_out")  # hidden by CSS in app.py
        self._send("va-turn")

    def _send(self, kind: str, **data: str | int) -> None:
        fields = "".join(f' data-{k}="{html.escape(str(v))}"' for k, v in data.items())
        self._box.html(f'<span class="{kind}" data-turn="{self.turn}"{fields}>.</span>')

    def say(self, wav: bytes | None) -> None:
        if wav:
            self.clips.append(wav)
            self._send("va-clip", wav=base64.b64encode(wav).decode())

    def finish(self, note: str = "", end: bool = False) -> None:
        """Tell the orb the reply is complete, so it can listen again."""
        self._send("va-done", count=len(self.clips), note=note, end="1" if end else "")
