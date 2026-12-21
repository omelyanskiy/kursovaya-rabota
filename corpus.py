import json
from pathlib import Path

CORPUS = Path(__file__).resolve().parent / "data" / "corpus.json"


def demo_corpus():
    data = json.loads(CORPUS.read_text(encoding="utf-8"))
    documents, queries = [], []
    for topic, title, variants, questions in data["topics"]:
        for variant_id, variant in enumerate(variants, 1):
            for context_id, context in enumerate(data["contexts"], 1):
                for note_id, note in enumerate(data["notes"], 1):
                    key = f"demo/{topic}/{variant_id}-{context_id}-{note_id}"
                    documents.append((key, title, f"{variant} {context} {note}", topic))
        queries.extend({"id": f"{topic}-{i}", "topic": topic, "text": text}
                       for i, text in enumerate(questions, 1))
    return documents, queries


def read_jsonl(path):
    documents, keys = [], set()
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("ожидается JSON-объект")
                fields = [record.get(name) for name in ("key", "title", "body", "topic")]
                if any(not isinstance(value, str) or not value.strip() or "\0" in value for value in fields):
                    raise ValueError("поля key, title, body и topic должны содержать непустой текст без NUL")
                key, title, body, topic = map(str.strip, fields)
                if key.startswith("demo/") or key in keys:
                    raise ValueError("зарезервированный или повторный ключ")
            except ValueError as error:
                raise ValueError(f"Строка {number}: {error}") from error
            keys.add(key)
            documents.append((key, title, body, topic))
    if not documents:
        raise ValueError("В файле нет документов.")
    return documents
