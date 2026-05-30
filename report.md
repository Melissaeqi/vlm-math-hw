# Report

## Track

Выбранный трек:

```text
A 
Правда модель использованы из трека b так как я не поняла, как это сделать иначе, и device = mps
```

## Что реализовано

- [x] dataset.py
- [x] processor.py
- [x] model.py
- [x] train.py
- [x] benchmark.py

## Конфигурация

```text
config path: configs/track_a_cpu.yaml, configs/inference_math.yaml
seed: 42
device:mps
dtype: float32
max_steps: 3
batch size: 1
```

## Результаты

```text
public tests: 14 passed in 1.74s
train loss:
step: 1 loss: 4.82185173034668
step: 2 loss: 4.173847675323486
step: 3 loss: 4.467044830322266
benchmark accuracy:
"overall": 0.5,
"subject/geometry": 0.6666666666666666,
"subject/plots": 0.0
```

## Использованные ресурсы

```text
CPU/GPU: mps
VRAM: 0, 24 ram
время обучения:  около 30 сек
```

## Анализ ошибок

Приведите 3 ошибки модели:

1. toy_dev_001 моедль поидее не выдала никакой из ответов
2. toy_dev_003 модель аналогично не выдала вариант ответа
3. больше на моих примерах нет ошибок, так как я следовала треку A

## Комментарии

Что оказалось самым сложным, что бы вы улучшили?

Понять что делать, не потеряться во всех *.md,  ну и так и не знаю, что делать с tiny/local-or-mocked как это предпологалось реализовывать

## Критерии оценивания

См. файл [`GRADING.md`](GRADING.md).
