# Бенчмарки и русская озвучка

## Основной бенчмарк

Сравнивает синтез английской речи на 128 репликах из `test` Bazinga. Каждая модель
получает один и тот же текст и голосовой референс из `train` в двух вариантах —
исходном и очищенном Sidon. В конце есть графики качества и скорости, таблица с
покрытием и аудиопримеры. Ноутбук можно запустить в Kaggle или Colab. Для
Higgs TTS 3 4B нужен совместимый GPU. На T4 ноутбук его пропускает.
[Открыть основной ноутбук](voice-cloning-benchmark.ipynb)

## Тест русской озвучки

Переводит 12 английских реплик из `test` Bazinga на русский и сравнивает шесть
моделей на одном переводе. На двух T4 режимы с Sidon и без него идут параллельно
для каждой модели. ECAPA измеряет сходство голоса с английским оригиналом. WER
сравнивает расшифровку озвучки от Whisper с русским текстом, поданным на синтез.
При достижении 30-минутного лимита отчёт сохраняет готовые замеры и их покрытие.
[Открыть русский ноутбук](voice-cloning-ru-benchmark.ipynb)

Сохранённые графики и таблицы можно посмотреть сразу. Для нового прогона
импортируйте ноутбук в Kaggle, включите **Internet** и **GPU T4 ×2**, разрешите
чтение `HF_TOKEN` в Secrets и нажмите **Run All**. Аккаунту Hugging Face нужен
доступ к Bazinga.

В конце русского ноутбука есть плеер с выбором модели и реплики. Он ставит рядом
английский оригинал и обе русские озвучки. Если папка старого прогона с
`utterances.csv` и WAV ещё доступна, запустите только ячейку плеера. В самом файле
сохранён один пример OmniVoice.

## Перевод одной реплики из терминала

Для пайплайна выбрали `k2-fsa/OmniVoice`, учитывая сходство голоса и ошибки
распознавания синтезированной речи в обоих языках. С исходным референсом модель
получила ECAPA 0,515 и WER 12,66% на 128 английских репликах, а также ECAPA 0,305
и WER 10,77% на 12 русских репликах.

Скрипт распознаёт английскую реплику через Whisper, переводит её через OPUS-MT и
синтезирует русскую речь по английскому голосовому референсу через
`k2-fsa/OmniVoice`. Поддерживаются CPU и CUDA. [Скрипт dub_line.py](../dub_line.py)

### Запуск на CPU

Выполните из корня репозитория с Python 3.11 или 3.12. Нужен `ffmpeg` в `PATH`.

```bash
python3.12 -m venv .venv-dub
source .venv-dub/bin/activate
```

Для Linux установите CPU-сборку PyTorch и TorchAudio.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchaudio==2.8.0
```

На Mac с Apple Silicon установите эти пакеты из PyPI.

```bash
python -m pip install torch==2.8.0 torchaudio==2.8.0
```

Остальные зависимости и команда запуска одинаковы для Linux и macOS.

```bash
python -m pip install omnivoice==0.2.1 transformers==5.8.0 speechbrain==1.1.2 sentencepiece sacremoses soundfile
python dub_line.py line.wav --device cpu --sidon off --output result
```

Для первого запуска возьмите короткую разборчивую английскую реплику. Веса
скачаются в кэш Hugging Face, после чего скрипт создаст `result/dubbed.wav` и
`result/result.json`. В JSON поле `device` будет равно `cpu`.
Если загрузка весов через Xet зависла, повторите запуск с `HF_HUB_DISABLE_XET=1`.

Для NVIDIA установите сборку PyTorch и TorchAudio под свой драйвер, например
из индекса `https://download.pytorch.org/whl/cu128`. Укажите `--device cuda` или
`--device auto` для автоматического выбора.

Передайте готовую реплику до 30 секунд или задайте границы через `--start` и
`--end`. По умолчанию голосовой референс берётся из входного фрагмента. Для
отдельной записи используйте `--reference voice.wav`, для её очистки — `--sidon on`.

Результат — `result/dubbed.wav` и `result/result.json` с текстами, WER, CER, ECAPA
и длительностью обработки. Доступен дополнительный оценщик `--wavlm`.

### Тесты без GPU и весов моделей

В обычном окружении Python достаточно установить инструменты проверки.
Для теста нарезки WAV нужен `ffmpeg`. Тесты ноутбука проверяют логику бенчмарка
с подставными воркерами. Для полного замера моделей используйте GPU.

```bash
python -m pip install pytest ruff mypy
python -m pytest -q tests/test_dub_line.py tests/test_sidon_benchmark.py
python -m ruff check --line-length 100 --select E,W,I,UP dub_line.py tests
python -m mypy --ignore-missing-imports --check-untyped-defs dub_line.py
```

Для подбора размера батча и проверки MOSS есть [отдельный технический ноутбук](tts-batch-size-and-moss-check.ipynb).
