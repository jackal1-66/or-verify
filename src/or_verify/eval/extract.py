"""Pull the program out of a model's answer, and the result out of the program's output."""

import json
import math
import re
from dataclasses import dataclass

_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
RESULT_PREFIX = "RESULT "
STATUSES = {"optimal", "infeasible", "unbounded"}


def extract_code(completion: str) -> str | None:
    """The last fenced code block tagged ```python, ```py or untagged; None if there is none.

    The last block, because models that "think aloud" often show fragments first and
    the full program at the end. An unterminated block (output cut off) counts as none.
    """
    blocks = _FENCE.findall(completion)
    return blocks[-1] if blocks else None


@dataclass(frozen=True)
class Result:
    status: str  # one of STATUSES
    objective: float | None  # None unless status == "optimal"


def parse_result(stdout: str) -> Result | None:
    """The program's last ``RESULT {...}`` line, or None if absent or malformed."""
    for line in reversed(stdout.splitlines()):
        if not line.startswith(RESULT_PREFIX):
            continue
        try:
            data = json.loads(line[len(RESULT_PREFIX) :])
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or data.get("status") not in STATUSES:
            return None
        status = data["status"]
        if status != "optimal":
            return Result(status, None)
        objective = data.get("objective")
        # bool is an int subclass in Python; True must not count as objective 1.
        if isinstance(objective, bool) or not isinstance(objective, int | float):
            return None
        if not math.isfinite(objective):
            return None
        return Result(status, float(objective))
    return None
