from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _LLMModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class LLMFinding(_LLMModel):
    clause_id: str = Field(min_length=1, max_length=40)
    category: str = Field(min_length=1, max_length=80)
    severity: Literal["high", "medium", "low"]
    quote: str = Field(default="", max_length=2000)
    reason: str = Field(min_length=1, max_length=2000)
    suggestion: str = Field(min_length=1, max_length=3000)


class LLMReview(_LLMModel):
    findings: list[LLMFinding] = Field(default_factory=list)


class LLMParty(_LLMModel):
    role: str = Field(default="", max_length=40)
    name: str = Field(min_length=1, max_length=120)


class LLMMetadata(_LLMModel):
    parties: list[LLMParty] = Field(default_factory=list)
    amount_text: str = Field(default="", max_length=120)
    currency: str = Field(default="", max_length=20)
    term: str = Field(default="", max_length=300)
    effective_condition: str = Field(default="", max_length=300)

