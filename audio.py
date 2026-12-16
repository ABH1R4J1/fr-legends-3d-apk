"""Procedural retro-stylized sound effects using numpy and pygame.mixer."""

from __future__ import annotations

import numpy as np
import pygame


class SoundManager:
    """Generates lightweight procedural SFX at startup with graceful fallback."""

    def __init__(self) -> None:
        self.enabled = False
        self.muted = False
        self.sample_rate = 22050
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._drift_channel: pygame.mixer.Channel | None = None
        self._engine_channel: pygame.mixer.Channel | None = None

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=self.sample_rate, size=-16, channels=2, buffer=1024)
            self._build_sounds()
            self.enabled = True
        except Exception:
            self.enabled = False

    def _to_sound(self, wave: np.ndarray, volume: float = 0.4) -> pygame.mixer.Sound:
        clipped = np.clip(wave * volume, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        stereo = np.column_stack([pcm, pcm])
        return pygame.sndarray.make_sound(stereo)

    def _tone(self, freq: float, dur: float, wave_type: str = "sine", decay: float = 4.0) -> np.ndarray:
        t = np.linspace(0.0, dur, int(self.sample_rate * dur), endpoint=False)
        if wave_type == "square":
            sig = np.sign(np.sin(2.0 * np.pi * freq * t))
        elif wave_type == "saw":
            sig = 2.0 * ((t * freq) % 1.0) - 1.0
        else:
            sig = np.sin(2.0 * np.pi * freq * t)
        env = np.exp(-decay * t)
        return sig * env

    def _build_sounds(self) -> None:
        sr = self.sample_rate

        # Countdown beep & GO!
        self._sounds["beep"] = self._to_sound(self._tone(520.0, 0.16, "sine", 8.0), 0.35)
        self._sounds["go"] = self._to_sound(
            np.concatenate([self._tone(780.0, 0.12, "saw", 6.0), self._tone(1040.0, 0.28, "sine", 4.5)]),
            0.35,
        )

        # Checkpoint & Clip Zone chimes
        self._sounds["checkpoint"] = self._to_sound(
            np.concatenate([self._tone(660.0, 0.09, "sine", 7.0), self._tone(880.0, 0.16, "sine", 6.0)]),
            0.28,
        )
        self._sounds["clip"] = self._to_sound(
            np.concatenate([self._tone(880.0, 0.07, "sine", 8.0), self._tone(1174.6, 0.14, "sine", 6.0)]),
            0.32,
        )

        # Boost pad whoosh
        dur = 0.35
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        freq = np.linspace(220.0, 920.0, len(t))
        whoosh = np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-3.5 * t)
        self._sounds["boost"] = self._to_sound(whoosh, 0.35)

        # Lap / Finish fanfare
        notes = [523.25, 659.25, 783.99, 1046.5]
        fanfare = np.concatenate([self._tone(n, 0.11, "sine", 5.0) for n in notes])
        self._sounds["lap"] = self._to_sound(fanfare, 0.35)

        # JDM Turbo Blow-Off Flutter ("stututu")
        pulses = [self._tone(1650.0 - i * 180.0, 0.055, "sine", 28.0) for i in range(4)]
        self._sounds["flutter"] = self._to_sound(np.concatenate(pulses), 0.24)

        # Drift tire screech loop (filtered noise)
        rng = np.random.default_rng(7)
        screech_len = int(sr * 0.6)
        noise = rng.uniform(-1.0, 1.0, screech_len)
        t_s = np.linspace(0.0, 0.6, screech_len, endpoint=False)
        screech = (noise * 0.35 + np.sin(2.0 * np.pi * 1350.0 * t_s) * 0.25) * 0.5
        self._sounds["drift"] = self._to_sound(screech, 0.16)

        # Soft stylized engine loop
        eng_len = int(sr * 0.4)
        t_e = np.linspace(0.0, 0.4, eng_len, endpoint=False)
        eng = 0.55 * np.sin(2.0 * np.pi * 85.0 * t_e) + 0.3 * np.sin(2.0 * np.pi * 170.0 * t_e)
        self._sounds["engine"] = self._to_sound(eng, 0.12)

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            self.stop_loops()
        return self.muted

    def play(self, name: str) -> None:
        if not self.enabled or self.muted:
            return
        snd = self._sounds.get(name)
        if snd is not None:
            snd.play()

    def update_continuous(self, speed_ratio: float, drift_intensity: float, active: bool) -> None:
        if not self.enabled or self.muted or not active:
            self.stop_loops()
            return

        # Engine hum volume scales with speed
        if self._engine_channel is None or not self._engine_channel.get_busy():
            self._engine_channel = self._sounds["engine"].play(loops=-1)
        if self._engine_channel is not None:
            self._engine_channel.set_volume(0.18 + 0.35 * min(1.0, speed_ratio))

        # Drift screech
        if drift_intensity > 0.05:
            if self._drift_channel is None or not self._drift_channel.get_busy():
                self._drift_channel = self._sounds["drift"].play(loops=-1)
            if self._drift_channel is not None:
                self._drift_channel.set_volume(min(0.65, 0.15 + drift_intensity * 0.5))
        else:
            if self._drift_channel is not None and self._drift_channel.get_busy():
                self._drift_channel.stop()

    def stop_loops(self) -> None:
        if self._drift_channel is not None:
            self._drift_channel.stop()
        if self._engine_channel is not None:
            self._engine_channel.stop()
