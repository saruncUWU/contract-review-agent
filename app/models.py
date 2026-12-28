from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Block:
    text: str
    page: int | None
    paragraph_index: int
    start: int
    end: int


@dataclass
class ParseResult:
    text: str
    blocks: list[Block]
    method: str
    note: str

    def info(self) -> dict[str, str]:
        return {"method": self.method, "note": self.note}


@dataclass
class Clause:
    id: str
    heading: str
    text: str
    start: int
    end: int
    page: int | None
    paragraph_index: int | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Risk:
    id: str
    category: str
    severity: str
    title: str
    clause_id: str | None
    quote: str | None
    start: int | None
    end: int | None
    reason: str
    suggestion: str
    basis: str
    source: str
    clause_heading: str | None = None
    page: int | None = None
    paragraph_index: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

