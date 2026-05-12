"""Warning-audio playback."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from shutil import which
from subprocess import DEVNULL, Popen


DEFAULT_WARNING_SOUND = Path(__file__).resolve().parents[2] / "warning.mp3"


@dataclass
class WarningSoundPlayer:
    """Play the warning MP3 without blocking the UI."""

    sound_path: Path = DEFAULT_WARNING_SOUND
    _process: Popen | None = field(default=None, init=False, repr=False)

    def play(self) -> bool:
        player = which("afplay")
        path = self.sound_path.expanduser()
        if player is None or not path.exists():
            return False

        self._reap()
        if self._process is not None:
            return True

        self._process = Popen([player, str(path)], stdout=DEVNULL, stderr=DEVNULL)
        return True

    def stop(self) -> None:
        if self._process is None:
            return
        if self._process.poll() is None:
            self._process.terminate()
        self._process = None

    def _reap(self) -> None:
        if self._process is not None and self._process.poll() is not None:
            self._process = None
