import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "2c4055b12046f11709e9df2c122e59ffbdc2f900"
DIMENSIONS, MAX_TOKENS, BATCH = 384, 128, 16


@lru_cache(maxsize=1)
def encoder():
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    cache = ROOT / ".model-cache" / MODEL / REVISION
    for name in ("tokenizer.json", "onnx/model_quantized.onnx"):
        if not (cache / name).is_file():
            hf_hub_download(MODEL, name, revision=REVISION, local_dir=cache)

    tokenizer = Tokenizer.from_file(str(cache / "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(cache / "onnx/model_quantized.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def embed(texts):
    tokenizer, session = encoder()
    vectors = []
    for offset in range(0, len(texts), BATCH):
        batch = tokenizer.encode_batch(texts[offset:offset + BATCH])
        mask = np.array([tokens.attention_mask for tokens in batch], dtype=np.int64)
        inputs = {
            "input_ids": np.array([tokens.ids for tokens in batch], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([tokens.type_ids for tokens in batch], dtype=np.int64),
        }
        hidden = session.run(None, {spec.name: inputs[spec.name] for spec in session.get_inputs()})[0]
        weights = mask.astype(np.float32)[..., None]
        pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        vectors.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        if len(texts) > 100 and (offset + BATCH) % 320 == 0:
            print(f"Эмбеддинги: {min(offset + BATCH, len(texts))}/{len(texts)}", file=sys.stderr)
    return checked(np.vstack(vectors), len(texts))


def checked(vectors, count):
    if (vectors.shape != (count, DIMENSIONS) or vectors.dtype != np.float32
            or not np.isfinite(vectors).all() or not np.any(vectors, axis=1).all()):
        raise ValueError("Ожидаются ненулевые 384-мерные векторы float32.")
    return vectors


def cached_embeddings(texts):
    settings = ["python-q8-mean-l2-v1", MODEL, REVISION, DIMENSIONS, MAX_TOKENS, BATCH, texts]
    key = hashlib.sha256(json.dumps(settings, ensure_ascii=False).encode()).hexdigest()
    path = ROOT / ".embeddings" / f"{key}.npy"
    if path.is_file():
        return checked(np.load(path, allow_pickle=False), len(texts))
    vectors = embed(texts)
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        np.save(file, vectors, allow_pickle=False)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return vectors
