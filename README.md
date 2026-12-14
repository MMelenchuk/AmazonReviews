# Определение тональности отзывов Amazon

Курсовой проект по глубокому обучению. Вариант F, Advanced. По английскому тексту отзыва модель оценивает вероятность положительной метки (1). Метка 0 соответствует отрицательному отзыву.

## Подготовка

Использован снимок от 14.12.2026 набора [Amazon Sentiment Spectrum: Reviews Dataset](https://www.kaggle.com/datasets/walimuhammadahmad/amazone-reviews) Wali M. Ahmad. На Kaggle указана лицензия Apache 2.0. Скачайте ZIP, сохраните его в корне проекта под именем archive.zip. Внутри нужен amazon_reviews.csv со столбцами Review и Label.

Откройте каталог проекта в PyCharm. В Windows с Python 3.9.13 x64 выполните в PowerShell из каталога проекта (первую команду пропустите для готового окружения):

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe analysis_reviews.py
```

В PyCharm выберите интерпретатор .venv\Scripts\python.exe. На компьютере автора использован Intel Core i5-12450H, 4 вычислительных потока PyTorch, CPU. Для воспроизведения под Windows требуется совместимая сборка PyTorch 2.8.0. GPU не нужен.

## Эксперименты

prepare.py проверяет разметку и удаляет повторы после токенизации. Из 400 000 строк остаётся 399 994. Разбиение по классам при seed 42 даёт 319 995 обучающих, 39 999 валидационных и 40 000 тестовых строк. Словарь из 10 000 токенов строится по обучающим текстам.

train.py сравнивает усреднение эмбеддингов (E0), CNN (E1), LSTM (E2), Transformer Encoder (E3) и CNN с dropout 0,3 (E4). Вход ограничен 64 токенами. Размер батча 128, три эпохи, Adam с шагом 0,003, BCEWithLogitsLoss. После каждой эпохи учитывается F1 класса 1 на валидации. Лучшие веса и словарь сохраняются локально в experiments/best.pt. Повторный запуск обучения перезаписывает результаты. analysis_reviews.py строит распределение длин и сравнивает длины 32 и 64 на валидации.

## Проверка и прогноз

После обучения выполните:

```powershell
.\.venv\Scripts\python.exe train.py --evaluate
.\.venv\Scripts\python.exe train.py --predict "The battery lasts all day and the screen is bright."
```

Первая команда печатает тестовые метрики и создаёт errors.json с индексами, ответами и текстами ошибок. Вторая возвращает вероятность класса 1. Порог классификации равен 0,5. Метрики и графики находятся в experiments/. Веса воспроизводятся запуском train.py.


## Результат

В репозитории сохранён архив experiments.zip с графиками, конфигурациями, метриками и весами лучшей модели. Для проверки без повторного обучения выполните prepare.py и распакуйте архив в корне проекта с сохранением каталога experiments.

По валидационной F1 выбрана LSTM E2 на третьей эпохе (0,9139). Тестовая accuracy 0,91365, precision 0,9190, recall 0,90725, F1 0,9131. Для примера с батареей и экраном вероятность положительного класса равна 0,7397.

SHA-256 исходного ZIP: 3ED501B5325B2920A35AA40584D25BF3A14DA6ECEEC1023DC828E70EEDCC179D.
