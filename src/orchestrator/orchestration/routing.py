from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from orchestrator.orchestration.kv_routing import KVRoutePolicy


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    confidence: float

    def __post_init__(self) -> None:
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between zero and one")


@dataclass(frozen=True, slots=True)
class Model:
    invoke: Callable[[tuple[str, ...]], Awaitable[Answer]]
    cost_units: int

    def __post_init__(self) -> None:
        if type(self.cost_units) is not int or self.cost_units < 0:
            raise ValueError("Model cost must be a non-negative integer")


class BudgetExceeded(ValueError):
    """The next model call would exceed the invocation budget."""


class VerificationFailed(ValueError):
    """The fallback answer failed the configured verification."""


class ScenarioBudget:
    """Shared fixed-cost budget for a single asyncio event loop."""

    def __init__(self, units: int) -> None:
        if type(units) is not int or units < 0:
            raise ValueError("Scenario budget must be a non-negative integer")
        self._remaining = units

    @property
    def remaining_units(self) -> int:
        return self._remaining

    def reserve(self, model: Model) -> None:
        if model.cost_units > self._remaining:
            raise BudgetExceeded("Scenario budget cannot cover the next model call")
        self._remaining -= model.cost_units


@dataclass(frozen=True, slots=True)
class Cascade:
    small: Model
    large: Model
    threshold: float
    budget_units: int
    scenario_budget: ScenarioBudget | None = None
    verify: Callable[[tuple[str, ...], Answer], bool] | None = None
    kv_policy: KVRoutePolicy | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.threshold <= 1:
            raise ValueError("Threshold must be between zero and one")
        if type(self.budget_units) is not int or self.budget_units < 0:
            raise ValueError("Invocation budget must be a non-negative integer")
        if self.kv_policy is not None and self.verify is None:
            raise ValueError("KV routing requires a task verifier")

    async def _invoke(self, model: Model, inputs: tuple[str, ...]) -> Answer:
        if self.scenario_budget is not None:
            self.scenario_budget.reserve(model)
        return await model.invoke(inputs)

    async def __call__(self, inputs: tuple[str, ...]) -> str:
        if self.small.cost_units > self.budget_units:
            raise BudgetExceeded("Budget cannot cover the small model")
        policy = self.kv_policy
        promoted = (
            policy is not None and self.small.cost_units + self.large.cost_units <= self.budget_units
            and self.large.cost_units - self.small.cost_units <= policy.max_extra_cost
            and (self.scenario_budget is None
                 or self.small.cost_units + self.large.cost_units <= self.scenario_budget.remaining_units)
            and policy.prefer_large(inputs)
        )
        primary, secondary = (self.large, self.small) if promoted else (self.small, self.large)
        first = await self._invoke(primary, inputs)
        if first.confidence >= self.threshold and (self.verify is None or self.verify(inputs, first)):
            return first.text
        if self.small.cost_units + self.large.cost_units > self.budget_units:
            raise BudgetExceeded("Budget cannot cover escalation to the large model")
        fallback = await self._invoke(secondary, inputs)
        if self.verify is not None and not self.verify(inputs, fallback):
            raise VerificationFailed("Fallback answer failed verification")
        return fallback.text
