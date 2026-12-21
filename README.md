# Семантический поиск в PostgreSQL

Консольная программа на Python для поиска по эмбеддингам MiniLM в PostgreSQL с pgvector и HNSW.

## Запуск из Visual Studio

Откройте папку проекта через **Файл → Открыть → Папка**. Выполните команды в терминале PowerShell. Если локальный экземпляр уже настроен, используйте готовое окружение `.venv`.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python search.py start-db
& $python search.py search "Как вернуть хранилище к состоянию до сбоя?" --k 5
```

Для первого запуска на другом компьютере понадобятся Python 3.12 и работающий PostgreSQL с pgvector. Создайте базу `semantic`, скопируйте `.env.example` в `.env` и заполните параметры. Для другого имени базы, адреса или пользователя задайте `DATABASE_URL`.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python search.py init
& $python search.py seed
& $python search.py index
& $python search.py search "Как вернуть хранилище к состоянию до сбоя?" --k 5
```

Для первой загрузки зависимостей и модели нужен интернет. Порт подготовленной базы указан в `COURSE_DB_PORT` в локальном `.env`.

## Команды

```powershell
& $python search.py search "Как вернуть данные после сбоя?" --mode exact --k 5 --explain
& $python search.py search "Как вернуть данные после сбоя?" --mode hnsw --k 5 --ef 40 --explain
& $python search.py benchmark --repeats 7
& $python search.py ingest data/example.jsonl
```

Замеры запускаются на базе с полным набором `seed` до импорта своих данных. Результат сохраняется в `results/benchmark.json`.
