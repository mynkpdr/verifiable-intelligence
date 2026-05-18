from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

VerificationMode = Literal["live", "controlled", "demo"]
AgentStatus = Literal["pending", "running", "accepted", "rejected", "failed"]
ChartType = Literal[
    "metric",
    "table",
    "bar",
    "ranked_bar",
    "lollipop",
    "line",
    "area",
    "scatter",
    "bubble",
    "histogram",
    "heatmap",
    "none",
]


class VerificationRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=4_000)
    model: str | None = None
    mode: VerificationMode = "live"
    maxRows: int = Field(default=500, ge=1, le=5_000)
    maxBytesBilled: int | str | None = None

    @field_validator("mode")
    @classmethod
    def normalize_mode(cls, value: str) -> str:
        return "controlled" if value == "demo" else value


class TableColumn(BaseModel):
    name: str
    type: str
    mode: str | None = None
    description: str | None = None


class TableInfo(BaseModel):
    project: str
    dataset: str
    table: str
    resourceType: str = "TABLE"
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    columns: list[TableColumn] = Field(default_factory=list)
    sampleRows: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def full_name(self) -> str:
        return f"{self.project}.{self.dataset}.{self.table}"


class SchemaResponse(BaseModel):
    generatedAt: datetime
    allowlistVersion: str
    datasetName: str
    datasetSummary: str
    plainLanguageFields: list[str]
    tables: list[TableInfo]
    sampleQuestions: list[str]


class VerificationTask(BaseModel):
    objective: str
    filters: list[str] = Field(default_factory=list)
    ranking: str | None = None
    expectedOutput: str
    assumptions: list[str] = Field(default_factory=list)


class VisualizationSpec(BaseModel):
    type: ChartType = "table"
    title: str
    subtitle: str | None = None
    x: str | None = None
    y: str | None = None
    color: str | None = None
    value: str | None = None
    label: str | None = None
    size: str | None = None
    sort: Literal["none", "x", "y_asc", "y_desc"] = "none"
    reason: str


class ResultColumn(BaseModel):
    name: str
    type: str
    mode: str | None = None


class Proof(BaseModel):
    bigQueryJobId: str
    jobConsoleUrl: str
    dryRunBytes: str
    totalBytesProcessed: str
    totalBytesBilled: str
    cacheHit: bool
    rowCount: int
    resultChecksum: str
    createdAt: datetime
    location: str
    elapsedSeconds: float | None = None
    plannerRequestId: str | None = None
    judgeRequestId: str | None = None


class AgentCandidate(BaseModel):
    id: str
    name: str
    tool: str = "codex"
    approach: str
    sql: str
    code: str | None = None
    notes: str = ""


class AgentExecution(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    name: str
    tool: str
    approach: str
    status: AgentStatus
    sql: str | None = None
    code: str | None = None
    rows: list[dict[str, Any]] = Field(default_factory=list)
    result_schema: list[ResultColumn] = Field(default_factory=list, alias="schema")
    proof: Proof | None = None
    rowCount: int = 0
    checksum: str | None = None
    comparisonSignature: str | None = None
    mistake: str | None = None
    error: str | None = None


class ComparisonResult(BaseModel):
    verdict: Literal["all_agree", "two_of_three_agree", "no_consensus", "failed"]
    agreements: list[str] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    correction: str
    details: list[str] = Field(default_factory=list)
    matrix: list[dict[str, Any]] = Field(default_factory=list)
    finalAgentId: str | None = None


class VerificationResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    runId: str
    question: str
    model: str
    mode: VerificationMode
    task: VerificationTask
    agents: list[AgentExecution]
    comparison: ComparisonResult
    answer: str
    manualVerification: list[str]
    rows: list[dict[str, Any]]
    result_schema: list[ResultColumn] = Field(alias="schema")
    visualizations: list[VisualizationSpec]
    proof: Proof


class HealthResponse(BaseModel):
    ok: bool
    app: str
    env: str
    version: str
    allowedModels: list[str]
    defaultModel: str
    datasetName: str
    datasetSummary: str
    sampleQuestions: list[str]
    liveAgentsDefault: bool = True
