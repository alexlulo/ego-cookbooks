"""Client for the the-ego decision API.

One function, no dependencies, typed answers. The API returns probabilities over
fixed options rather than generated text, so nothing here parses a model's prose.

    from ego_decision import Client

    client = Client("http://localhost:8071", api_key="...")
    answer = client.decide(
        "Dana asks for write access to production billing to fix an incident.",
        route={"type": "choice",
               "instructions": "Who must approve this request?",
               "criteria": {"self_service": "The requester.",
                            "line_manager": "Their line manager.",
                            "security": "The security function."}})
    answer["route"]["choice"]        # 'line_manager'
    answer["route"]["confidence"]    # 0.28 - low enough to escalate

The environment variables EGO_URL and EGO_API_KEY are used when the arguments are
omitted, so a shell with them exported needs no configuration here.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

__all__ = ["Client", "DecisionError", "Uncertain", "DEFAULT_TIMEOUT"]

DEFAULT_TIMEOUT = 120.0


class DecisionError(RuntimeError):
    """The service refused the request; `status` and `detail` say why."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class Uncertain(LookupError):
    """Raised by `decide_or_escalate` when confidence is below the threshold."""

    def __init__(self, answer: dict[str, Any], threshold: float) -> None:
        super().__init__(
            f"confidence {answer.get('confidence')} below threshold {threshold}")
        self.answer = answer


class Client:
    """A thin, synchronous client. One instance per process is enough."""

    def __init__(self, url: str | None = None, *,
                 api_key: str | None = None,
                 timeout: float = DEFAULT_TIMEOUT) -> None:
        self.url = (url or os.environ.get("EGO_URL") or "http://127.0.0.1:8071").rstrip("/")
        self.api_key = api_key or os.environ.get("EGO_API_KEY")
        if not self.api_key:
            raise DecisionError(401, "no API key: pass api_key= or set EGO_API_KEY")
        self.timeout = timeout

    # -- transport ---------------------------------------------------------

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.url}{path}", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise DecisionError(error.code,
                                error.read().decode("utf-8", "replace")[:600]) from error

    # -- api ---------------------------------------------------------------

    def readyz(self) -> dict[str, Any]:
        """Liveness plus the live configuration. Gate deploys on
        `calibration_matches`, not on the HTTP status alone."""
        with urllib.request.urlopen(f"{self.url}/readyz", timeout=10) as response:
            return json.loads(response.read())

    def decide(self, state: Any, *, explain: bool = False,
               **questions: dict[str, Any]) -> dict[str, Any]:
        """Ask one or more typed questions about `state`.

        Returns the `answers` object: one entry per question id, each carrying the
        selected option (or probability), the per-option distribution and a
        confidence where the type defines one.
        """
        if not questions:
            raise ValueError("at least one question is required")
        body: dict[str, Any] = {"state": state, "questions": questions}
        if explain:
            # Each segment is another forward pass, so this is opt-in; it is also
            # why a question may not be named "explain".
            body["explain"] = True
        payload = self._post("/v1/systemone", body)
        return payload.get("answers", {})

    def decide_full(self, state: Any, *, explain: bool = False,
                    **questions: dict[str, Any]) -> dict[str, Any]:
        """The whole response, including `latency_ms`, `cached`, `run_id`, `basis`."""
        body: dict[str, Any] = {"state": state, "questions": questions}
        if explain:
            body["explain"] = True
        return self._post("/v1/systemone", body)

    def receipt(self, decision_id: str) -> dict[str, Any]:
        """What produced a decision: input digest, answer, configuration, evidence."""
        with urllib.request.urlopen(
                urllib.request.Request(f"{self.url}/receipts/{decision_id}",
                                       headers={"Authorization":
                                                f"Bearer {self.api_key}"}),
                timeout=self.timeout) as response:
            return json.loads(response.read())

    def decide_or_escalate(self, state: Any, *, question_id: str,
                           threshold: float = 0.7,
                           **questions: dict[str, Any]) -> dict[str, Any]:
        """Answer if confident enough, otherwise raise Uncertain.

        The whole point of a calibrated model is this branch: `choice` says what,
        `confidence` says whether to act on it.
        """
        answers = self.decide(state, **questions)
        answer = answers.get(question_id)
        if answer is None:
            raise KeyError(f"no answer for {question_id!r}")
        confidence = answer.get("confidence")
        if answer.get("type") == "noul":
            probability = float(answer.get("noul", 0.0))
            confidence = max(probability, 1.0 - probability)
        if confidence is None or confidence < threshold:
            raise Uncertain(answer, threshold)
        return answer

    # -- convenience -------------------------------------------------------

    def classify(self, state: Any, criteria: dict[str, str], *,
                 instructions: str, question_id: str = "label") -> dict[str, Any]:
        return self.decide(state, **{question_id: {
            "type": "choice", "instructions": instructions, "criteria": criteria}
        }).get(question_id, {})

    def yes_no(self, state: Any, statement: str, *,
               question_id: str = "check") -> float:
        """p(true) that the statement holds of the state."""
        answer = self.decide(state, **{question_id: {
            "type": "noul", "instructions": statement}}).get(question_id, {})
        return float(answer.get("noul", 0.0))

    def score(self, state: Any, levels: list[str], *,
              instructions: str, question_id: str = "level") -> dict[str, Any]:
        """Rate on an ordered rubric.

        `score` in the answer is the probability-weighted level (1.37 on a 0-3
        rubric), not an index; `probabilities` carries the per-level distribution
        and `legend` maps index to description.
        """
        return self.decide(state, **{question_id: {
            "type": "score", "instructions": instructions, "criteria": levels}
        }).get(question_id, {})


def _main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Call the decision API once.")
    parser.add_argument("--url", default=os.environ.get("EGO_URL"))
    parser.add_argument("--state", required=True)
    parser.add_argument("--question", default="Is this urgent?")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="raise Uncertain below this confidence")
    args = parser.parse_args()

    client = Client(args.url)
    began = time.perf_counter()
    answer = client.decide_or_escalate(
        args.state, question_id="check", threshold=args.threshold or 0.0,
        check={"type": "noul", "instructions": args.question})["check"]
    print(json.dumps(answer, indent=2))
    print(f"wall {(time.perf_counter() - began) * 1000:.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
