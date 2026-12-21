import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from psycopg import Error

from benchmark import run_benchmark
from corpus import demo_corpus, read_jsonl
from database import configure_search, connect, neighbors, require_index, run_sql, save_documents, vector_value
from embeddings import cached_embeddings, embed


def arguments():
    parser = argparse.ArgumentParser(description="Семантический поиск в PostgreSQL")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("start-db", help="Запустить подготовленный локальный PostgreSQL")
    commands.add_parser("init", help="Создать расширение, схему и таблицу")
    commands.add_parser("seed", help="Загрузить 2700 учебных документов")
    commands.add_parser("index", help="Построить индекс HNSW")
    ingest = commands.add_parser("ingest", help="Загрузить документы из JSONL")
    ingest.add_argument("file", type=Path)
    search = commands.add_parser("search", help="Найти ближайшие документы")
    search.add_argument("query")
    search.add_argument("--mode", choices=("hnsw", "exact"), default="hnsw")
    search.add_argument("--k", type=int, default=10)
    search.add_argument("--ef", type=int, default=40)
    search.add_argument("--explain", action="store_true")
    benchmark = commands.add_parser("benchmark", help="Сравнить HNSW с точным поиском")
    benchmark.add_argument("--repeats", type=int, default=7)
    benchmark.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    args = parser.parse_args()
    if args.command == "search":
        if not args.query.strip() or "\0" in args.query:
            parser.error("Нужен непустой текст запроса без NUL.")
        if not 1 <= args.k <= 100 or not 1 <= args.ef <= 1000:
            parser.error("Допустимые значения --k от 1 до 100, --ef от 1 до 1000.")
        if args.mode == "hnsw" and args.ef < args.k:
            parser.error("Для HNSW значение --ef должно быть не меньше --k.")
    if args.command == "benchmark" and not 1 <= args.repeats <= 100:
        parser.error("Допустимые значения --repeats от 1 до 100.")
    return args


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def start_local_db():
    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env")
    local = root / ".postgres"
    bin_dir = Path(os.getenv("COURSE_PG_BIN") or local / "runtime" / "Library" / "bin")
    pg_ctl = bin_dir / "pg_ctl.exe"
    data = local / "data"
    if not pg_ctl.is_file() or not (data / "PG_VERSION").is_file():
        raise ValueError("Локальный экземпляр не подготовлен. Укажите параметры работающей базы в .env.")
    command = [str(pg_ctl), "-D", str(data)]
    if subprocess.run([*command, "status"], stdout=subprocess.DEVNULL).returncode == 0:
        print("Локальный PostgreSQL уже запущен.")
        return
    subprocess.run([*command, "-l", str(local / "postgres.log"), "-w", "start"], check=True)


def run(args, db):
    if args.command == "init":
        run_sql(db, "schema.sql")
        return "Схема semantic_search готова."
    if args.command == "index":
        start = perf_counter()
        run_sql(db, "index.sql")
        elapsed = (perf_counter() - start) * 1000
        require_index(db)
        return json_text({"index_command_ms": elapsed})
    if args.command in ("seed", "ingest"):
        documents = demo_corpus()[0] if args.command == "seed" else read_jsonl(args.file)
        vectors = cached_embeddings([f"{title}. {body}" for _, title, body, _ in documents])
        save_documents(db, documents, vectors)
        return json_text({"processed": len(documents)})
    if args.command == "benchmark":
        result = run_benchmark(db, args.repeats)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json_text(result) + "\n", encoding="utf-8")
        return json_text(result["summary"])
    if args.mode == "hnsw":
        require_index(db)
    vector = vector_value(embed([args.query])[0])
    with db.transaction():
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        configure_search(db, args.mode, args.ef)
        result = {"mode": args.mode, "query": args.query,
                  "hits": neighbors(db, vector, args.k, args.mode)}
        if args.explain:
            result["plan"] = neighbors(db, vector, args.k, args.mode, explain=True)
    return json_text(result)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    args = arguments()
    try:
        if args.command == "start-db":
            start_local_db()
            return
        with connect() as db:
            print(run(args, db))
    except (Error, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
