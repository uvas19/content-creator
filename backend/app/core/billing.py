"""Credit reservation, settlement, and automatic refund ledger."""

from __future__ import annotations

from app.core.errors import ErrorCode, GenerationError


class CreditLedger:
    """Tracks per-user credits with reserve -> commit / refund semantics for async jobs."""

    def __init__(self, *, default_balance: int = 1000) -> None:
        self._default_balance = default_balance
        self._balances: dict[str, int] = {}
        self._reservations: dict[str, tuple[str, int]] = {}

    def get_balance(self, user_id: str) -> int:
        return self._balances.setdefault(user_id, self._default_balance)

    def reserve(self, user_id: str, job_id: str, amount: int) -> None:
        if amount <= 0:
            return
        balance = self.get_balance(user_id)
        if balance < amount:
            raise GenerationError(
                ErrorCode.INSUFFICIENT_CREDITS,
                f"Insufficient credits: need {amount}, available {balance}.",
                http_status=402,
                details={"required": amount, "available": balance},
            )
        self._balances[user_id] = balance - amount
        self._reservations[job_id] = (user_id, amount)

    def commit(self, job_id: str) -> None:
        self._reservations.pop(job_id, None)

    def refund(self, job_id: str) -> None:
        reservation = self._reservations.pop(job_id, None)
        if reservation is None:
            return
        user_id, amount = reservation
        self._balances[user_id] = self.get_balance(user_id) + amount
