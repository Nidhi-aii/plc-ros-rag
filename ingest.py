"""Parse docs/ -> chunk -> embed -> store in Chroma.
Usage: python ingest.py --chunk 500 --overlap 50
Chunk size is in WORDS (a rough proxy for tokens)."""
import argparse
import pathlib
from pypdf import PdfReader
from common import embedder, get_collection


def load_pages(path):
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        for i, page in enumerate(PdfReader(str(path)).pages, start=1):
            yield i, page.extract_text() or ""
    elif suffix in (".txt", ".md"):
        yield 1, path.read_text(errors="ignore")


def chunk_words(text, size, overlap):
    words = text.split()
    step = max(size - overlap, 1)
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if len(piece) >= 10:  # drop tiny fragments (headers, page numbers)
            yield " ".join(piece)
        if start + size >= len(words):
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--docs", default="docs")
    a = ap.parse_args()

    ids, texts, metas = [], [], []
    for path in sorted(pathlib.Path(a.docs).glob("*")):
        for page_no, text in load_pages(path):
            for j, ch in enumerate(chunk_words(text, a.chunk, a.overlap)):
                ids.append(f"{path.name}-p{page_no}-{j}")
                texts.append(ch)
                metas.append({"source": path.name, "page": page_no})
    print(f"{len(texts)} chunks from {len(set(m['source'] for m in metas))} files")

    col = get_collection(a.chunk, a.overlap, create=True)
    model = embedder()
    for i in range(0, len(texts), 256):
        b = slice(i, i + 256)
        emb = model.encode(texts[b], normalize_embeddings=True).tolist()
        col.add(ids=ids[b], documents=texts[b], metadatas=metas[b], embeddings=emb)
    print(f"indexed -> collection docs_c{a.chunk}_o{a.overlap}")


if __name__ == "__main__":
    main()
