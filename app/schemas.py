"""Request and response models of the HTTP API."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator

MAX_CHARS = 2000      # longest accepted text; the models read at most 128 tokens anyway
MAX_BATCH = 32        # most texts accepted in one batch request

Mode = Literal["fast", "accurate"]


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("text must not be empty")
    return value


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS, description="Persian text to classify")
    mode: Mode = Field("fast", description="'fast' = FaBERT; 'accurate' = FaBERT + TookaBERT-Large, probabilities averaged")

    @field_validator("text")
    @classmethod
    def _check_text(cls, value: str) -> str:
        return _not_blank(value)


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH)
    mode: Mode = "fast"

    @field_validator("texts")
    @classmethod
    def _check_texts(cls, values: list[str]) -> list[str]:
        for value in values:
            if len(value) > MAX_CHARS:
                raise ValueError(f"each text must have at most {MAX_CHARS} characters")
            _not_blank(value)
        return values


class Prediction(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    processed_text: str
    mode: Mode


class PredictResponse(Prediction):
    latency_ms: float


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    mode: Mode
    latency_ms: float
