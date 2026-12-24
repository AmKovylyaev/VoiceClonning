import shutil
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import dub_line


def test_default_model_is_omnivoice():
    args = dub_line.parser().parse_args(["line.wav", "--output", "result"])
    assert args.model == "omni"


def row(model, *, sidon=False, n=128, wer=0.1, wavlm=0.5):
    return dict(base=model, sidon=sidon, n_synth=n, n_quality=n, n_wavlm=n, wer=wer, wavlm=wavlm)


def test_auto_uses_complete_omnivoice_mode_and_ignores_other_models():
    report = {
        "sample": {"count": 128},
        "rows": [
            row("qwen", sidon=True, wer=0.01),
            row("omni", wer=0.08),
            row("omni", sidon=True, n=127, wer=0.02),
        ],
    }
    assert dub_line.select_sidon(report, "wer", "auto") == (False, 0.08)
    assert dub_line.select_sidon(report, "wer", "on") == (True, None)


def test_auto_maximizes_similarity_and_never_uses_incomplete_scores():
    report = {
        "sample": {"count": 128},
        "rows": [
            row("omni", wavlm=0.31),
            row("omni", sidon=True, wavlm=0.56),
            dict(row("omni", wavlm=0.91), n_wavlm=3),
        ],
    }
    assert dub_line.select_sidon(report, "wavlm", "auto") == (True, 0.56)
    with pytest.raises(ValueError, match="полного покрытия"):
        dub_line.select_sidon(dict(report, rows=report["rows"][2:]), "wavlm", "auto")


def test_auto_accepts_russian_benchmark_schema():
    report = {
        "expected": 12,
        "sidon": True,
        "rows": [
            {"key": "omni", "synthesized": 12, "ecapa": 0.73, "ecapa_n": 12},
        ],
    }
    assert dub_line.select_sidon(report, "ecapa", "auto") == (True, 0.73)


def test_wer_and_cer_keep_russian_letters_and_remove_punctuation():
    result = dub_line.error_rates("Привет, Ёж!", "привет еж")
    assert result == {"wer": 0.0, "cer": 0.0}
    assert dub_line.error_rates("привет мир", "привет")["wer"] == 0.5


def test_parse_timestamp_and_order():
    assert dub_line.parse_timestamp("00:01:02.500") == 62.5
    assert dub_line.parse_timestamp("1:02,5") == 62.5
    assert dub_line.parse_timestamp("1.5") == 1.5
    with pytest.raises(ValueError):
        dub_line.parse_timestamp("0:73")


def test_auto_falls_back_to_cpu_without_cuda():
    unavailable = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    assert dub_line.choose_device("auto", unavailable) == "cpu"
    with pytest.raises(ValueError, match="CUDA недоступна"):
        dub_line.choose_device("cuda", unavailable)
    available = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    assert dub_line.choose_device("auto", available) == "cuda"
    assert dub_line.choose_device("cpu", available) == "cpu"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
def test_ffmpeg_cuts_requested_window_and_preserves_audible_input(tmp_path):
    src = tmp_path / "input.wav"
    with wave.open(str(src), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x10" * 48000)
    dst = tmp_path / "clip.wav"
    dub_line.decode_utterance(src, dst, start=0.5, end=2)
    with wave.open(str(dst), "rb") as audio:
        assert audio.getnframes() == 24000
        assert audio.readframes(1) == b"\x00\x10"
