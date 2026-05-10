from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

from .app import build_rag, settings_dict
from .config import load_settings
from .ingest import ingest as ingest_pipeline
from .logging_utils import log_event


app = typer.Typer(add_completion=False, help="Hybrid Search RAG learning CLI.")
console = Console()


@app.command()
def info(artifacts_dir: str = "artifacts"):
    """Print loaded settings (secrets redacted)."""
    s = load_settings(artifacts_dir=artifacts_dir)
    console.print(Panel.fit(json.dumps(settings_dict(s), indent=2), title="Settings"))


@app.command()
def ingest(
    source: Path = typer.Option(..., "--source", "-s", help="Folder or file with .txt/.md/.pdf"),
    namespace: str = typer.Option("default", help="Pinecone namespace to use"),
    artifacts_dir: str = typer.Option("artifacts", help="Local artifacts directory"),
):
    """Load -> chunk -> build BM25 -> upsert vectors into Pinecone."""
    s = load_settings(artifacts_dir=artifacts_dir)
    res = ingest_pipeline(settings=s, source=source, namespace=namespace)
    console.print(Panel.fit(json.dumps(res, indent=2), title="Ingest result"))


@app.command()
def ask(
    question: str,
    namespace: str = typer.Option("default", help="Pinecone namespace to use"),
    artifacts_dir: str = typer.Option("artifacts", help="Local artifacts directory"),
    top_k: int = typer.Option(8, help="Final fused top_k"),
):
    """Single-shot hybrid retrieval + RAG answer."""
    s = load_settings(artifacts_dir=artifacts_dir)
    rag = build_rag(s, namespace=namespace)
    out = rag.answer(question, top_k=top_k)
    log_event("ask_done", model=out.model, hits=len(out.hits))
    console.print(Panel.fit(out.answer, title="Answer"))


@app.command()
def chat(
    namespace: str = typer.Option("default", help="Pinecone namespace to use"),
    artifacts_dir: str = typer.Option("artifacts", help="Local artifacts directory"),
):
    """Interactive loop."""
    s = load_settings(artifacts_dir=artifacts_dir)
    rag = build_rag(s, namespace=namespace)
    console.print(Panel.fit("Type a question, or 'exit'.", title="Chat"))
    while True:
        q = console.input("\n[bold]You[/bold]> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        out = rag.answer(q)
        console.print(Panel.fit(out.answer, title=f"Groq ({out.model})"))


@app.command()
def eval(
    set: Path = typer.Option(..., "--set", help="JSONL with {'question','must_contain': [...]}"),
    namespace: str = typer.Option("default", help="Pinecone namespace"),
    artifacts_dir: str = typer.Option("artifacts", help="Local artifacts directory"),
    limit: Optional[int] = typer.Option(None, help="Limit examples"),
):
    """Tiny eval: checks whether answers contain required strings."""
    s = load_settings(artifacts_dir=artifacts_dir)
    rag = build_rag(s, namespace=namespace)

    rows = set.read_text(encoding="utf-8").splitlines()
    if limit is not None:
        rows = rows[:limit]

    passed = 0
    total = 0
    for line in rows:
        if not line.strip():
            continue
        ex = json.loads(line)
        q = ex["question"]
        must = ex.get("must_contain") or []
        out = rag.answer(q)
        ans = out.answer.lower()
        ok = all(m.lower() in ans for m in must)
        total += 1
        passed += 1 if ok else 0
        console.print(
            Panel.fit(
                json.dumps(
                    {
                        "question": q,
                        "ok": ok,
                        "must_contain": must,
                        "model": out.model,
                    },
                    indent=2,
                ),
                title=f"Eval {total}",
            )
        )

    console.print(Panel.fit(f"Passed {passed}/{total}", title="Summary"))


if __name__ == "__main__":
    app()

