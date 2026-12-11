"""WeChat OPUS_RAW_V1 inbound voice notes decode to a WAV instead of failing as SILK.

WeChat's iLink bot API ships newer voice notes (``encode_type=7``) as a framed raw-Opus
container that is still named ``.silk``: 13-byte magic, sample-rate index, channel count, one
reserved byte, then Opus packets each prefixed with a 2-byte little-endian length. pilk rejects
those with "Wrong Header !OPUS_RA", which used to cost the whole local-STT half of a voice
message. Real SILK files must keep taking the pilk path.
"""

import struct
import wave
from pathlib import Path

import pytest

from speech.transcription.audio import (
    _prepare_audio_for_transcription,
    _read_weixin_opus_raw_header,
)

MAGIC = b"#!OPUS_RAW_V1"


def _opus_packets(seconds: float = 0.4, rate: int = 16000) -> list[bytes]:
    """Encode a short tone as Opus packets the way WeChat frames them."""
    av = pytest.importorskip("av")
    import numpy as np

    encoder = av.CodecContext.create("libopus", "w")
    encoder.sample_rate = rate
    encoder.layout = av.AudioLayout("mono")
    encoder.format = av.AudioFormat("s16")
    encoder.open()

    frame_size = rate // 50  # 20 ms
    packets: list[bytes] = []
    total = int(seconds * rate)
    for start in range(0, total, frame_size):
        chunk = np.zeros(frame_size, dtype="<i2")
        for i in range(frame_size):
            chunk[i] = int(6000 * np.sin(2 * np.pi * 440 * (start + i) / rate))
        frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = rate
        for packet in encoder.encode(frame):
            packets.append(bytes(packet))
    for packet in encoder.encode(None):
        packets.append(bytes(packet))
    return packets


def _container(packets: list[bytes], *, rate_index: int = 2, channels: int = 1) -> bytes:
    body = b"".join(struct.pack("<H", len(p)) + p for p in packets)
    return MAGIC + bytes([rate_index, channels, 0]) + body


def test_header_detects_opus_raw_container(tmp_path):
    path = tmp_path / "voice.silk"
    path.write_bytes(_container(_opus_packets()))
    assert _read_weixin_opus_raw_header(path) == (16000, 1)


@pytest.mark.parametrize("blob", [b"\x02#!SILK_V3" + b"\x00" * 32, b"", MAGIC, b"RIFF....WAVE"])
def test_header_ignores_everything_else(tmp_path, blob):
    path = tmp_path / "voice.silk"
    path.write_bytes(blob)
    assert _read_weixin_opus_raw_header(path) is None


def test_opus_raw_voice_decodes_to_wav(tmp_path):
    path = tmp_path / "voice.silk"
    path.write_bytes(_container(_opus_packets()))

    converted, cleanup_dir, error = _prepare_audio_for_transcription(str(path))

    assert error is None
    assert converted and Path(converted).is_file()
    try:
        with wave.open(converted) as wav:
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getframerate() in (8000, 12000, 16000, 24000, 48000)
            assert wav.getnframes() > 0
    finally:
        if cleanup_dir:
            import shutil

            shutil.rmtree(cleanup_dir, ignore_errors=True)


def test_dropped_packets_are_skipped(tmp_path):
    packets = _opus_packets()
    path = tmp_path / "voice.silk"
    path.write_bytes(_container(packets[:1] + [b""] + packets[1:]))

    converted, cleanup_dir, error = _prepare_audio_for_transcription(str(path))

    assert error is None and converted
    if cleanup_dir:
        import shutil

        shutil.rmtree(cleanup_dir, ignore_errors=True)


def test_truncated_packet_reports_an_error(tmp_path):
    packets = _opus_packets()
    path = tmp_path / "voice.silk"
    path.write_bytes(_container(packets)[:-4])

    converted, cleanup_dir, error = _prepare_audio_for_transcription(str(path))

    assert converted is None and cleanup_dir is None
    assert error and "Opus" in error["error"]


def test_real_silk_still_uses_pilk(tmp_path, monkeypatch):
    pilk = pytest.importorskip("pilk")
    source = tmp_path / "src.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    silk = tmp_path / "voice.silk"
    pilk.encode(str(source), str(silk))
    assert silk.read_bytes().startswith(b"#!SILK_V3")

    calls: list[str] = []

    def fake_silk_to_wav(src, dst, *args, **kwargs):
        calls.append(src)
        Path(dst).write_bytes(b"RIFF" + b"\x00" * 64)

    monkeypatch.setattr(pilk, "silk_to_wav", fake_silk_to_wav)
    converted, cleanup_dir, error = _prepare_audio_for_transcription(str(silk))

    assert error is None and converted
    assert calls == [str(silk)]
    if cleanup_dir:
        import shutil

        shutil.rmtree(cleanup_dir, ignore_errors=True)
