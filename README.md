# Локальный детектор генеративных изображений

Исследовательский прототип для бинарной классификации фотографий и полностью синтезированных кадров. Использует EfficientNet-B0 и обучаемый линейный слой. Перед первым анализом необходимо получить веса по инструкции ниже. Проверка частичных подмен и калибровка вероятности не проводились. Порог классификации равен 0,5.

## Быстрый запуск обученной модели

Скачайте [архив проверенных весов и результатов](https://github.com/kirnik55/generative-image-detector/releases/download/pilot-v1/SynthBuster-results.zip). В папку results рядом с app.py положите из архива файл large.pt. Из корня проекта в Windows PowerShell выполните:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
~~~

Откройте http://127.0.0.1:8000/. Сетевой доступ при анализе не требуется. На общем тесте из 48 кадров вариант на 32 изображениях дал 32 верных решения, вариант на 128 изображениях — 34. Результаты проверки и графики находятся в results. При пороге 0,5 вторая модель пропустила 11 из 24 синтетических кадров. В интерфейсе показана некалиброванная оценка.

## Данные с Kaggle

В ноутбуке Kaggle через Add Input подключите обе публикации версии 1:

- [SynthBuster](https://www.kaggle.com/datasets/erengencturk/synthbuster) — синтетические изображения, папка `dalle2`.
- [Synthbuster Real RAISE Part](https://www.kaggle.com/datasets/ngovanphuong2604/synthbuster-real-raise-part) — соответствующие фотографии, папка `synthbuster_real_raise`.

Первоначальный корпус описали Quentin Bammey (Synthbuster: Towards Detection of Diffusion Model Generated Images, DOI 10.1109/OJSP.2023.3337714) и Duc-Tien Dang-Nguyen и соавторы (RAISE: A Raw Images Dataset for Digital Image Forensics, DOI 10.1145/2713168.2741693). Данные не входят в репозиторий. При использовании учитывайте условия первоисточников. Не публикуйте изображения при выгрузке результатов.

Файл Kaggle_Run.ipynb содержит подготовку манифеста, два обучения, независимую проверку и сбор выходного ZIP. Импортируйте его в Kaggle через File → Import Notebook, подключите оба набора, включите Internet для получения стандартных весов ImageNet и нажмите Run All. В результирующем архиве есть `results/large.pt`. При локальном обучении передайте реальные каталоги вместо путей в примере. Скрипту достаточно 88 сопоставленных пар. Разбиение определяет манифест, менять его между запусками нельзя.

## Запуск в Windows PowerShell, Python 3.11

Из каталога, содержащего app.py:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v test_prepare
.\.venv\Scripts\python.exe prepare.py --real "D:\data\synthbuster_real_raise" --fake "D:\data\synthbuster\dalle2" --out manifest.csv
.\.venv\Scripts\python.exe experiment.py --manifest manifest.csv --out repeat
.\.venv\Scripts\python.exe test_model.py --manifest manifest.csv --out repeat
Copy-Item repeat\large.pt results\large.pt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
~~~

Если обучение выполнено в Kaggle, распакуйте каталог results рядом с app.py и пропустите команды подготовки, обучения и повторной оценки. Откройте http://127.0.0.1:8000/. Для пакета PyTorch и исходных весов при первом обучении требуется сеть. Предсказание с обученными весами работает локально. Перезапустите сервер после замены весов. Для повторного обучения укажите новый каталог вывода.

## Состав и проверка

prepare.py сопоставляет файлы по идентификатору исходной сцены, создаёт непересекающиеся группы и вычисляет SHA-256. experiment.py однократно извлекает признаки в режиме eval, обучает два независимых линейных классификатора, сохраняет полные веса, журналы, предсказания, метрики, график и матрицы ошибок. test_model.py загружает оба файла весов и пересчитывает метрики по изображениям тестовых групп. test_prepare.py проверяет разбиение на технических фикстурах. Числа из этих тестов не характеризуют качество модели.

model.py задаёт подготовку, классификатор и Grad-CAM. app.py обслуживает GET /, GET /health и POST /analyze. В POST передаются исходные байты одного JPEG или PNG. В ответе label, probability (от 0 до 1), heatmap (PNG в Base64). В браузере отображается процент. Пример:

~~~powershell
curl.exe --data-binary "@example.jpg" -H "Content-Type: image/jpeg" http://127.0.0.1:8000/analyze
~~~

Лимиты: 8 МиБ, 24 миллиона пикселей, один кадр и одна одновременная проверка. Веса берутся только с диска сервера. Не выставляйте учебный сервис с открытым доступом в Интернет. Проблемы запуска: 503 — отсутствует results/large.pt; 422 — ошибка декодирования, неподдерживаемый тип или число пикселей; 413 — превышение лимита байтов; 429 — анализ уже выполняется.

## Автоматический эксперимент

В [GitHub Actions](https://github.com/kirnik55/generative-image-detector/actions/workflows/pilot.yml) выберите Run workflow. Сценарий загружает 88 пар из открытых публикаций Kaggle, выполняет обучение и повторную оценку, проверяет API, запускает браузер и сохраняет результаты в архиве SynthBuster-results. Для ручного запуска загрузчика установите `python -m pip install kagglehub` и выполните `python fetch_pairs.py`. Папки для prepare.py в этом случае — data/real и data/fake. Загрузчик и ноутбук могут выбирать разные подмножества при отличии версии источников. Для точного сравнения проверьте состав групп по SHA-256.

Для проверки интерфейса после обучения в отдельном терминале установите `python -m pip install playwright requests` и выполните `python verify_ui.py`. Нужны установленный Google Chrome, локальный манифест и уже запущенное приложение. Скрипт проверяет отказы на некорректные запросы и сопоставляет класс в браузере с ответом API для одного кадра тестовой группы. Скрипт architecture_counts.py выводит число параметров исходных моделей.

Редактируемые схемы находятся в diagrams. Локальный манифест с путями и пользовательские данные исключены из Git.

