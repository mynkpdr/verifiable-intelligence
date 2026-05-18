from __future__ import annotations

import hashlib
from pathlib import Path

import orjson
from pydantic import BaseModel, ConfigDict, Field


class AllowedRoutine(BaseModel):
    project: str
    dataset: str
    routine: str

    @property
    def full_name(self) -> str:
        return f"{self.project}.{self.dataset}.{self.routine}".lower()


class AllowedResource(BaseModel):
    project: str
    dataset: str
    table: str
    resourceType: str = "TABLE"
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    columnDescriptions: dict[str, str] = Field(default_factory=dict)
    sampleQuestions: list[str] = Field(default_factory=list)

    @property
    def full_name(self) -> str:
        return f"{self.project}.{self.dataset}.{self.table}".lower()

    @property
    def quoted_name(self) -> str:
        return f"`{self.project}.{self.dataset}.{self.table}`"


class Allowlist(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: str = "local"
    datasetName: str = "Approved BigQuery dataset"
    datasetSummary: str = ""
    plainLanguageFields: list[str] = Field(default_factory=list)
    blockInformationSchema: bool = True
    resources: list[AllowedResource] = Field(default_factory=list)
    routines: list[AllowedRoutine] = Field(default_factory=list)
    sampleQuestions: list[str] = Field(default_factory=list)

    @property
    def resource_names(self) -> set[str]:
        return {resource.full_name for resource in self.resources}

    @property
    def routine_names(self) -> set[str]:
        return {routine.full_name for routine in self.routines}

    def contains_resource(self, name: str) -> bool:
        return name.lower() in self.resource_names

    def contains_routine(self, name: str) -> bool:
        return name.lower() in self.routine_names

    def all_sample_questions(self) -> list[str]:
        seen: set[str] = set()
        questions: list[str] = []
        for question in self.sampleQuestions:
            key = question.strip().lower()
            if key and key not in seen:
                seen.add(key)
                questions.append(question.strip())
        for resource in self.resources:
            for question in resource.sampleQuestions:
                key = question.strip().lower()
                if key and key not in seen:
                    seen.add(key)
                    questions.append(question.strip())
        return questions


def load_allowlist(path: Path) -> Allowlist:
    payload = path.read_bytes()
    parsed = Allowlist.model_validate(orjson.loads(payload))
    digest = hashlib.sha256(payload).hexdigest()[:12]
    return parsed.model_copy(update={"version": f"{parsed.version}:{digest}"})
