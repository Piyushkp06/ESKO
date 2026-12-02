from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from packguard.models import CheckSpec, Rule


class RulebookDocument(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str


class RulebookNote(BaseModel):
    code: str
    message: str
    rule_ids: list[str] = Field(default_factory=list)


class Rulebook(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name: str = Field(alias="rulebook")
    version: str
    market: str | list[str]
    documents: list[RulebookDocument] = Field(default_factory=list)
    rules: list[Rule]
    notes: list[RulebookNote] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_rule_ids(self) -> Rulebook:
        seen: set[str] = set()
        duplicates: set[str] = set()
        for rule in self.rules:
            if rule.id in seen:
                duplicates.add(rule.id)
            seen.add(rule.id)
        if duplicates:
            duplicate_ids = ", ".join(sorted(duplicates))
            raise ValueError(f"Duplicate rule id(s): {duplicate_ids}")
        return self

    @property
    def markets(self) -> list[str]:
        if isinstance(self.market, str):
            return [self.market]
        return self.market


__all__ = ["CheckSpec", "Rule", "Rulebook", "RulebookDocument", "RulebookNote"]
