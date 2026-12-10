"""Clause-level chunking. Each chunk carries its document title and section
heading, because a bare clause like "up to 2 per cent of the sum insured"
is useless without knowing whose policy it belongs to."""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # e.g. P07-3.1
    doc_id: str
    title: str
    heading: str
    text: str

    @property
    def indexed_text(self) -> str:
        return f"{self.title}. {self.heading}. {self.text}"


SECTION = re.compile(r"^Section \d+\. (.+)$")
CLAUSE = re.compile(r"^(\d+\.\d+) (.+)$")


def chunk_document(path: Path) -> list[Chunk]:
    lines = path.read_text(encoding="utf-8").splitlines()
    doc_id, title = path.stem, lines[0].removeprefix("Circular: ").strip()
    heading = title
    chunks = []
    for line in lines[1:]:
        if m := SECTION.match(line):
            heading = m.group(1)
        elif m := CLAUSE.match(line):
            chunks.append(Chunk(f"{doc_id}-{m.group(1)}", doc_id, title, heading, m.group(2)))
    return chunks


def load_corpus(folder: str | Path) -> list[Chunk]:
    return [c for p in sorted(Path(folder).glob("*.txt")) for c in chunk_document(p)]
