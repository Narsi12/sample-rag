"""
Run every chunking strategy against a real file and compare the output.

Usage:
    python scripts/demo_chunking.py
    python scripts/demo_chunking.py path/to/your/file.pdf
    python scripts/demo_chunking.py --strategy recursive --chunk-size 500 --overlap 80
    python scripts/demo_chunking.py --show-text   # print full chunk text, not just previews

Defaults to scripts/sample_docs/rag_explained.txt if no file is given.
'semantic' calls the local Ollama embedding model once per sentence, so it's
slower than the others and requires `ollama serve` to be running.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.loaders import load_document
from ingest.chunking import chunk_document, STRATEGIES
from embeddings.embedder import embed_texts

DEFAULT_FILE = Path(__file__).parent / "sample_docs" / "rag_explained.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", default=str(DEFAULT_FILE), help="document to chunk")
    parser.add_argument("--strategy", choices=list(STRATEGIES), help="only run this one strategy")
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=60)
    parser.add_argument("--show-text", action="store_true", help="print each chunk's full text")
    args = parser.parse_args()

    doc = load_document(args.file, filename=Path(args.file).name)
    print(f"Loaded {args.file} -> kind={doc.kind}, metadata={doc.metadata}")

    if doc.kind == "table":
        chunks = chunk_document(doc, chunk_size=args.chunk_size, chunk_overlap=args.overlap)
        print(f"\n=== structured_row === {len(chunks)} chunks")
        for c in chunks:
            print(" ", c.metadata)
            if args.show_text:
                print("   ", c.text)
        return

    strategies = [args.strategy] if args.strategy else list(STRATEGIES)

    for strategy in strategies:
        embed_fn = embed_texts if strategy == "semantic" else None
        chunks = chunk_document(
            doc, strategy=strategy, chunk_size=args.chunk_size, chunk_overlap=args.overlap, embed_fn=embed_fn
        )
        sizes = [len(c.text) for c in chunks]
        print(f"\n=== {strategy} === {len(chunks)} chunks, sizes={sizes}")
        for i, c in enumerate(chunks):
            preview = c.text if args.show_text else c.text[:100].replace("\n", " ")
            print(f"  [{i}] {c.metadata} {preview!r}")


if __name__ == "__main__":
    main()
