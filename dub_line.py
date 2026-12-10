#!/usr/bin/env python3
"""Translate and dub one English utterance into Russian with local models."""

import argparse
from dataclasses import dataclass
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from urllib.request import urlopen
import wave


MODELS = {
    'omni': ('k2-fsa/OmniVoice', '3fc979d1cd72492cd679c5ac2611e0d7ac047ba1', 'omnivoice'),
    'qwen': ('Qwen/Qwen3-TTS-12Hz-0.6B-Base', '5d83992436eae1d760afd27aff78a71d676296fc', 'qwen_tts'),
    'moss': ('OpenMOSS-Team/MOSS-TTS-Local-Transformer', '4ca6a06c14687c0b767a5215af63cf0503b6cf52', 'transformers'),
    'vox': ('openbmb/VoxCPM2', '7936080b41163874f38610f46f438e2c0757f9fd', 'voxcpm'),
    'cosy3': ('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', '29e01c4e8d000f4bcd70751be16fa94bf3d85a18', 'cosyvoice'),
}
ASR = ('openai/whisper-base', 'e37978b90ca9030d5170a5c07aadb050351a65bb')
TRANSLATOR = ('Helsinki-NLP/opus-mt-en-ru', 'bb09c99d180016eac6819df3dae68edb1690fdee')
SIDON = ('sarulab-speech/sidon-v0.1', 'b3b02d8bbd55fdbc410e6e46e76ef95ace4fbf52')
MIN_METRICS = {'wer', 'cer', 'rtf', 'time_mean'}
MAX_METRICS = {'ecapa', 'wavlm'}
SAMPLE_RATE = 16000
MAX_CLIP_SECONDS = 30


@dataclass(frozen=True)
class Selection:
    model: str
    sidon: bool
    score: float | None = None


def select_model(report, model, metric, sidon, available=None):
    allowed = set(MODELS) if available is None else set(available) & MODELS.keys()
    if model != 'auto':
        if model not in allowed:
            raise ValueError(f'Адаптер {model} недоступен. Установите его SDK или задайте --tts-env.')
        candidates = {model}
    else:
        candidates = allowed
    if not candidates:
        raise ValueError('Не найден TTS-адаптер. Установите минимум OmniVoice или Qwen3-TTS.')
    if not report:
        chosen = next(name for name in MODELS if name in candidates)
        return Selection(chosen, sidon == 'on')

    count = report.get('sample', {}).get('count')
    if type(count) is not int or count < 1:
        raise ValueError('В отчёте нет корректного размера выборки.')
    ranked = []
    for row in report.get('rows', []):
        base = row.get('base') or row.get('key', '').split('+', 1)[0]
        clean = bool(row.get('sidon'))
        if base not in candidates or (sidon != 'auto' and clean != (sidon == 'on')):
            continue
        coverage = ('n_wavlm' if metric == 'wavlm' else 'n_quality'
                    if metric in {'wer', 'cer', 'ecapa'} else 'n_synth')
        if row.get('n_synth') != count or row.get(coverage) != count:
            continue
        score = row.get(metric)
        if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
            ranked.append((score if metric in MIN_METRICS else -score, clean, base, score))
    if ranked:
        _, clean, base, score = min(ranked)
        return Selection(base, clean, score)
    if model != 'auto':
        return Selection(model, sidon == 'on')
    raise ValueError(f'В отчёте нет полного покрытия для {metric} у доступных русскоязычных адаптеров.')


def parse_timestamp(value):
    parts = value.replace(',', '.').split(':')
    if not 1 <= len(parts) <= 3 or any(not re.fullmatch(r'\d+(?:\.\d+)?', p) for p in parts):
        raise ValueError(f'Некорректное время: {value}')
    if any('.' in p for p in parts[:-1]):
        raise ValueError(f'Дробные значения разрешены только для секунд: {value}')
    numbers = list(map(float, parts))
    if any(n >= 60 for n in numbers[1:]):
        raise ValueError(f'Минуты и секунды должны быть меньше 60: {value}')
    return sum(n * 60**i for i, n in enumerate(reversed(numbers)))


def decode_utterance(src, dst, start=0.0, end=None):
    if not Path(src).is_file():
        raise ValueError(f'Аудиофайл не найден: {src}')
    if not math.isfinite(start) or start < 0 or (end is not None and (not math.isfinite(end) or end <= start)):
        raise ValueError('Конец реплики должен идти после начала.')
    length = end - start if end is not None else MAX_CLIP_SECONDS + .1
    if end is not None and length > MAX_CLIP_SECONDS:
        raise ValueError(f'Укажите одну реплику длиной до {MAX_CLIP_SECONDS} секунд.')
    if not shutil.which('ffmpeg'):
        raise RuntimeError('Установите FFmpeg и добавьте ffmpeg в PATH.')
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
           '-ss', f'{start:.6f}', '-i', str(src), '-map', '0:a:0', '-t', f'{length:.6f}',
           '-ac', '1', '-ar', str(SAMPLE_RATE), '-c:a', 'pcm_s16le', str(dst)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise ValueError(f'Не удалось прочитать аудио: {result.stderr.strip()}')
    with wave.open(str(dst), 'rb') as audio:
        seconds = audio.getnframes() / audio.getframerate()
    if seconds < .25:
        raise ValueError('Аудиофрагмент короче 0,25 секунды или пуст.')
    if seconds > MAX_CLIP_SECONDS + .002:
        raise ValueError(f'Дорожка длиннее {MAX_CLIP_SECONDS} секунд: передайте --start и --end.')
    if end is not None and seconds < length - .08:
        raise ValueError('Заданный конец реплики выходит за пределы дорожки.')
    return seconds


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold().replace('ё', 'е')
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in text).split())


def edit_ratio(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (left != right)))
        previous = current
    return previous[-1] / len(reference) if reference else None


def error_rates(reference, hypothesis):
    a, b = normalize(reference), normalize(hypothesis)
    return dict(wer=edit_ratio(a.split(), b.split()), cer=edit_ratio(a, b))


def choose_device(requested, torch):
    if requested == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA недоступна. Укажите --device auto или --device cpu.')
    return ('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else requested


def snapshot(repo, revision, **kwargs):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, revision=revision, **kwargs)


def asr_transcripts(paths, device):
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    path = snapshot(*ASR, allow_patterns=['*.json', '*.txt', 'model.safetensors'])
    processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
    dtype = torch.float32 if device == 'cpu' else torch.float16
    model = WhisperForConditionalGeneration.from_pretrained(path, dtype=dtype).to(device).eval()
    texts = []
    with torch.inference_mode():
        for file, language in paths:
            audio, rate = sf.read(file, dtype='float32')
            inputs = processor(audio, sampling_rate=rate, return_tensors='pt', return_attention_mask=True)
            ids = model.generate(input_features=inputs.input_features.to(device, dtype=dtype),
                                 attention_mask=inputs.attention_mask.to(device), language=language,
                                 task='transcribe', max_new_tokens=192)
            texts.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
    return texts


def translate(text, device):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    path = snapshot(*TRANSLATOR, allow_patterns=['*.json', '*.spm', '*.bin', '*.safetensors'])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    mt = AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval()
    inputs = tok(text, return_tensors='pt').to(device)
    with torch.inference_mode():
        ids = mt.generate(**inputs, max_new_tokens=160)
    return tok.decode(ids[0], skip_special_tokens=True).strip()


def clean_reference(src, dst, device):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from huggingface_hub import hf_hub_download
    from transformers import SeamlessM4TFeatureExtractor

    tool = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    fe, decoder = [torch.jit.load(hf_hub_download(SIDON[0], f'{part}_{device}.pt', revision=SIDON[1]),
                                 map_location=device).eval() for part in ('feature_extractor', 'decoder')]
    audio, rate = sf.read(src, dtype='float32')
    assert rate == SAMPLE_RATE
    wav = torch.from_numpy(audio).reshape(1,-1)
    wav = torchaudio.functional.highpass_biquad(wav * .9 / max(float(wav.abs().max()), 1e-8), rate, 50)
    padded = torch.nn.functional.pad(wav.flatten(), (160, 24160))
    inputs = tool(padded, sampling_rate=rate, return_tensors='pt')
    with torch.inference_mode():
        features = fe(inputs['input_features'].to(device))['last_hidden_state']
        restored = decoder(features.transpose(1,2)).flatten()[:-960][:len(audio)*3].cpu().numpy()
    if len(restored) != len(audio)*3 or not np.isfinite(restored).all():
        raise ValueError('Sidon не вернул корректный референс.')
    sf.write(dst, restored, 48000)


def voice_scores(source, dubbed, device, with_wavlm, work):
    import soundfile as sf
    import torch

    scores, errors = {'ecapa': None, 'wavlm': None}, {}
    audio = [sf.read(p, dtype='float32')[0] for p in (source, dubbed)]
    try:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        encoder = EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb',
                                                 savedir=str(work / 'ecapa'), local_strategy=LocalStrategy.COPY,
                                                 run_opts={'device': device})
        with torch.inference_mode():
            vec = [encoder.encode_batch(torch.from_numpy(x)[None].to(device)).flatten() for x in audio]
            scores['ecapa'] = torch.nn.functional.cosine_similarity(*vec, dim=0).item()
        del encoder, vec
    except Exception as error:
        errors['ecapa'] = str(error)
    if device == 'cuda':
        torch.cuda.empty_cache()
    if with_wavlm:
        try:
            revision = 'f48fe23232346069dd6f089a424e15858c920edd'
            url = f'https://raw.githubusercontent.com/huggingface/open-tts-leaderboard/{revision}/transformers/score_similarity.py'
            location = work / 'wavlm_sv.py'
            with urlopen(url, timeout=30) as response:
                location.write_bytes(response.read())
            spec = importlib.util.spec_from_file_location('wavlm_sv', location)
            backend = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(backend)
            checkpoint = backend._resolve_wavlm_seed_tts_checkpoint(
                None, backend.WAVLM_SEED_TTS_REPO_ID, backend.WAVLM_SEED_TTS_FILENAME, backend.WAVLM_SEED_TTS_SHA256)
            encoder = backend.WavLMSeedTtsEmbedder(checkpoint, backend.WAVLM_BACKBONE_CONFIG_ID,
                                                     device, torch.float32)
            if any(len(x) < encoder.min_samples for x in audio):
                raise ValueError('Одна из дорожек слишком короткая для WavLM.')
            scores['wavlm'] = torch.nn.functional.cosine_similarity(encoder([audio[0]]), encoder([audio[1]]), dim=-1).item()
        except Exception as error:
            errors['wavlm'] = str(error)
    return scores, errors


def synthesize(job):
    import numpy as np
    import soundfile as sf
    import torch

    key, device = job['model'], choose_device(job['device'], torch)
    repo, pinned, _ = MODELS[key]
    path = snapshot(repo, job.get('revision') or pinned,
                    ignore_patterns=['*.md', '*.png', 'flow.decoder.estimator*.onnx',
                                     'speech_tokenizer_*.batch.onnx', 'llm.rl.pt'])
    text, ref, ref_text = job['text'], job['ref'], job['ref_text']
    dtype = torch.float32 if device == 'cpu' else torch.float16
    if key == 'omni':
        from omnivoice import OmniVoice

        model = OmniVoice.from_pretrained(path, device_map=device, dtype=dtype)

        def generate():
            audio, rate = sf.read(ref, dtype='float32', always_2d=True)
            waves = model.generate(text=text, language='Russian', ref_audio=(torch.from_numpy(audio.T.copy()), rate),
                                   ref_text=ref_text)
            return waves[0], model.sampling_rate

    elif key == 'qwen':
        from qwen_tts import Qwen3TTSModel

        dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.get_device_capability()[0] >= 8 else torch.float32
        model = Qwen3TTSModel.from_pretrained(path, device_map=device, dtype=dtype, attn_implementation='sdpa')

        def generate():
            waves, rate = model.generate_voice_clone(text=text, language='Russian', ref_audio=ref, ref_text=ref_text)
            return waves[0], rate

    elif key == 'moss':
        import torchaudio
        from transformers import AutoModel, AutoProcessor

        codec = snapshot('OpenMOSS-Team/MOSS-Audio-Tokenizer', '3cd226ba2947efa357ef453bcad111b6eafba782')
        proc = AutoProcessor.from_pretrained(path, codec_path=codec, trust_remote_code=True)
        proc.audio_tokenizer = proc.audio_tokenizer.to(device)
        model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=dtype,
                                           attn_implementation='sdpa' if device == 'cuda' else 'eager').to(device).eval()

        def generate():
            audio, rate = sf.read(ref, dtype='float32', always_2d=True)
            wave = torch.from_numpy(np.ascontiguousarray(audio.T))
            sr = int(proc.model_config.sampling_rate)
            if rate != sr:
                wave = torchaudio.functional.resample(wave, rate, sr)
            codes = proc.encode_audios_from_wav([wave], sr)[0]
            batch = proc([[proc.build_user_message(text=text, reference=[codes])]], mode='generation')
            messages = proc.decode(model.generate(input_ids=batch['input_ids'].to(device),
                                                   attention_mask=batch['attention_mask'].to(device), max_new_tokens=512))
            return messages[0].audio_codes_list[0] if messages[0] and messages[0].audio_codes_list else None, sr

    elif key == 'vox':
        from voxcpm import VoxCPM

        model = VoxCPM.from_pretrained(path, optimize=False, device=device)

        def generate():
            return model.generate(text=text, prompt_wav_path=ref, prompt_text=ref_text), model.tts_model.sample_rate

    else:
        from cosyvoice.cli.cosyvoice import AutoModel

        model = AutoModel(model_dir=path, fp16=device == 'cuda')

        def generate():
            prefix = 'You are a helpful assistant.<|endofprompt|>' + ref_text
            chunks = [c['tts_speech'].detach().float().cpu().numpy().reshape(-1)
                      for c in model.inference_zero_shot(text, prefix, ref, stream=True)]
            return np.concatenate(chunks) if chunks else None, model.sample_rate

    if device == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        audio, rate = generate()
        if audio is None:
            raise ValueError('Модель не вернула звук.')
        audio = audio.detach().float().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio)
    audio = audio.reshape(-1)
    if not audio.size or not np.isfinite(audio).all() or rate <= 0:
        raise ValueError('Модель вернула некорректный звук.')
    if device == 'cuda':
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    sf.write(job['output'], audio, rate, subtype='PCM_16')
    return dict(seconds=len(audio)/rate, sample_rate=rate, synth_seconds=seconds, device=device)


def parse_tts_envs(values):
    envs = {}
    for value in values:
        key, separator, interpreter = value.partition('=')
        if not separator or key not in MODELS or not interpreter or key in envs:
            raise ValueError('--tts-env задаётся как МОДЕЛЬ=/путь/к/python, один раз на модель.')
        executable = shutil.which(os.path.expanduser(interpreter))
        if not executable:
            raise ValueError(f'Интерпретатор TTS не найден: {interpreter}')
        envs[key] = executable
    return envs


def local_adapters():
    from importlib.metadata import PackageNotFoundError, version

    available = {model for model, (_, _, module) in MODELS.items()
                 if model != 'moss' and importlib.util.find_spec(module) is not None}
    try:
        if version('transformers') == '5.0.0':
            available.add('moss')
    except PackageNotFoundError:
        pass
    return available


def parser():
    p = argparse.ArgumentParser(description='Перевести английскую аудиореплику на русский с сохранением голоса.')
    p.add_argument('audio', type=Path, help='WAV, MP3 или другой формат, который читает FFmpeg')
    p.add_argument('--start', type=parse_timestamp)
    p.add_argument('--end', type=parse_timestamp)
    p.add_argument('--reference', type=Path, help='Отдельная английская запись того же говорящего')
    p.add_argument('--reference-transcript', help='Текст отдельного голосового референса, если известен')
    p.add_argument('--source-lang', default='en', choices=['en'])
    p.add_argument('--target-lang', default='ru', choices=['ru'])
    p.add_argument('--benchmark', type=Path, help='benchmark-summary.json из ноутбука')
    p.add_argument('--model', choices=['auto', *MODELS], default='omni')
    p.add_argument('--metric', choices=sorted(MIN_METRICS | MAX_METRICS), default='wer')
    p.add_argument('--sidon', choices=['auto', 'on', 'off'], default='auto')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--wavlm', action='store_true', help='Добавить независимую оценку голоса WavLM')
    p.add_argument('--tts-env', action='append', default=[], metavar='МОДЕЛЬ=PYTHON')
    p.add_argument('--output', type=Path, required=True, help='Папка для dubbed.wav и result.json')
    p.add_argument('--overwrite', action='store_true')
    return p


def run(args):
    import torch

    if args.reference_transcript and not args.reference:
        raise ValueError('--reference-transcript требует --reference.')
    device = choose_device(args.device, torch)
    report = json.loads(args.benchmark.read_text()) if args.benchmark else None
    tts_envs = parse_tts_envs(args.tts_env)
    choice = select_model(report, args.model, args.metric, args.sidon, local_adapters() | tts_envs.keys())
    repo, revision, _ = MODELS[choice.model]
    selected_revision = (report or {}).get('sample', {}).get('model_revisions', {}).get(repo, '')
    if isinstance(selected_revision, str) and re.fullmatch('[a-f0-9]{40}', selected_revision):
        revision = selected_revision
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    targets = [out / name for name in ('dubbed.wav','result.json')]
    if not args.overwrite and any(path.exists() for path in targets):
        raise ValueError('В выходной папке уже есть результат. Укажите другую папку или --overwrite.')
    print(f'{repo} · {device} · Sidon: {"вкл" if choice.sidon else "выкл"}', file=sys.stderr, flush=True)
    times = {}
    errors = {}
    begin = time.perf_counter()

    def timed(name, fn, *params):
        start = time.perf_counter()
        try:
            return fn(*params)
        finally:
            times[name] = round(time.perf_counter() - start, 3)

    with tempfile.TemporaryDirectory(prefix='.dub-line-', dir=out) as folder:
        work = Path(folder)
        source = work / 'source.wav'
        start = args.start if args.start is not None else 0.
        source_seconds = timed('decode', decode_utterance, args.audio, source, start, args.end)
        reference = work / 'reference.wav' if args.reference else source
        if args.reference:
            decode_utterance(args.reference, reference)
        print('Распознавание и перевод…', file=sys.stderr, flush=True)
        requests = [(source, 'en')]
        if args.reference and not args.reference_transcript:
            requests.append((reference, 'en'))
        transcripts = timed('input_asr', asr_transcripts, requests, device)
        source_text = transcripts[0]
        ref_text = args.reference_transcript or transcripts[-1]
        if not normalize(source_text) or not normalize(ref_text):
            raise ValueError('Whisper не нашёл разборчивую речь в реплике или референсе.')
        russian = timed('translation', translate, source_text, device)
        if not normalize(russian):
            raise ValueError('Переводчик не вернул текст.')
        if choice.sidon:
            print('Очистка голосового референса Sidon…', file=sys.stderr, flush=True)
            cleaned = work / 'sidon.wav'
            timed('sidon', clean_reference, reference, cleaned, device)
            reference = cleaned
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
        print('Синтез русской реплики…', file=sys.stderr, flush=True)
        audio = work / 'dubbed.wav'
        job = dict(model=choice.model, device=device, revision=revision, text=russian,
                   ref=str(reference), ref_text=ref_text, output=str(audio))
        request = work / 'tts-job.json'
        response = work / 'tts-result.json'
        request.write_text(json.dumps(job, ensure_ascii=False))
        env = os.environ.copy()
        if device == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        command = [tts_envs.get(choice.model, sys.executable), str(Path(__file__).resolve()),
                   '--tts-worker', str(request), str(response)]
        timed('tts_total', lambda: subprocess.run(command, env=env, stdout=sys.stderr, check=True))
        synthesis = json.loads(response.read_text())
        scores = {'wer': None, 'cer': None, 'ecapa': None, 'wavlm': None}
        predicted = None
        print('Расчёт метрик…', file=sys.stderr, flush=True)
        metric_audio = work / 'dubbed-16k.wav'
        try:
            decode_utterance(audio, metric_audio)
        except (ValueError, RuntimeError, OSError) as error:
            errors['metric_audio'] = str(error)
        if 'metric_audio' not in errors:
            try:
                predicted, = timed('output_asr', asr_transcripts, [(metric_audio, 'ru')], device)
                scores.update(error_rates(russian, predicted))
            except (ValueError, RuntimeError, OSError) as error:
                errors['output_asr'] = str(error)
            sim, issues = timed('voice_metrics', voice_scores, source, metric_audio, device,
                                args.wavlm or args.metric == 'wavlm', work)
            scores.update(sim)
            errors.update(issues)
        metadata = dict(
            source=str(args.audio.resolve()), start_seconds=start, end_seconds=round(start+source_seconds, 3),
            source_language='en', target_language='ru', source_text=source_text, translated_text=russian,
            synthesized_transcript=predicted, model=repo, model_revision=revision, sidon=choice.sidon,
            device=synthesis['device'], benchmark_selection=dict(metric=args.metric, score=choice.score,
                run_id=(report or {}).get('sample', {}).get('run_id')),
            source_seconds=source_seconds, output_seconds=synthesis['seconds'], sample_rate=synthesis['sample_rate'],
            metrics=dict(scores, duration_error_seconds=abs(source_seconds-synthesis['seconds']),
                         rtf=synthesis['synth_seconds']/synthesis['seconds']),
            metric_notes={'wer_cer': 'ASR русской озвучки против текста перевода',
                          'ecapa_wavlm': 'Сходство с голосом исходной английской реплики'},
            metric_errors=errors, timings_seconds=dict(times, synthesis=synthesis['synth_seconds'],
                                                       wall=round(time.perf_counter()-begin,3)),
        )
        data = work / 'result.json'
        data.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        audio.replace(targets[0])
        data.replace(targets[1])
    print(russian)
    for path in targets:
        print(path)


def main():
    try:
        if len(sys.argv) == 4 and sys.argv[1] == '--tts-worker':
            job = json.loads(Path(sys.argv[2]).read_text())
            metadata = synthesize(job)
            Path(sys.argv[3]).write_text(json.dumps(metadata, allow_nan=False))
        else:
            run(parser().parse_args())
    except ImportError as error:
        print(f'Не хватает зависимости: {error}. См. установку в README_RU.md.', file=sys.stderr)
        return 2
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'Ошибка: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
