import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


DecisionMode = Literal["base", "kv-debias+dyncal", "adaptive-think+dyncal"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Option(StrictModel):
    id: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=2000)
    value: float | None = None


class Question(StrictModel):
    id: str = Field(min_length=1, max_length=100)
    type: Literal["binary", "choice", "score"]
    question: str = Field(min_length=1, max_length=2000)
    options: list[Option] = Field(min_length=2, max_length=8)
    positive_id: str | None = None

    @model_validator(mode="after")
    def check_options(self):
        ids = [o.id for o in self.options]
        if len(set(ids)) != len(ids):
            raise ValueError("Option IDs must be unique within a question")
        if self.type == "binary":
            if len(ids) != 2 or self.positive_id not in ids:
                raise ValueError("Binary requires two semantic options and a valid positive_id")
        elif self.positive_id is not None:
            raise ValueError("positive_id is only valid for binary questions")
        if self.type == "score":
            values = [o.value for o in self.options]
            if any(v is None or not math.isfinite(v) for v in values):
                raise ValueError("Score requires finite numeric values for all options")
            if len(set(values)) != len(values):
                raise ValueError("Score levels must have distinct values")
        elif any(o.value is not None for o in self.options):
            raise ValueError("Numeric values are only valid for score questions")
        return self


class DecisionRequest(StrictModel):
    state: str = Field(min_length=1, max_length=20000)
    questions: list[Question] = Field(min_length=1, max_length=100)
    mode: DecisionMode = "base"

    @model_validator(mode="after")
    def unique_questions(self):
        if len({q.id for q in self.questions}) != len(self.questions):
            raise ValueError("Question IDs must be unique")
        return self


class Record(StrictModel):
    id: str
    group_id: str
    language: Literal["en", "zh"]
    source: str
    state: str
    question: Question
    target: list[float]

    @model_validator(mode="after")
    def valid_target(self):
        if not self.state.strip():
            raise ValueError("Empty state")
        if len(self.target) != len(self.question.options):
            raise ValueError("Target length must match options")
        if any(not math.isfinite(x) or x < 0 for x in self.target):
            raise ValueError("Invalid target probability")
        if not math.isclose(sum(self.target), 1, abs_tol=1e-6):
            raise ValueError("Target must sum to 1")
        return self


def candidate_text(q: Question, option: Option) -> str:
    # IDs and option positions are deliberately excluded.
    return f"Task: {q.type}\nQuestion: {q.question}\nCandidate answer: {option.description}"
