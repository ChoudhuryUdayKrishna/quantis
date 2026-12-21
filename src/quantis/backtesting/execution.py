"""Execution and performance assumptions shared by both engines."""

from pydantic import BaseModel, ConfigDict, Field


class Execution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    capital: float = Field(100000, ge=1, le=1e12)
    cap: float = Field(1, gt=0, le=1)
    fee: float = Field(2, ge=0, le=1000)
    spread: float = Field(4, ge=0, le=1000)
    slip: float = Field(1, ge=0, le=1000)
    rf: float = Field(0.03, gt=-1, le=1)

    @property
    def rate(self) -> float:
        return (self.fee + self.spread / 2 + self.slip) / 10000
