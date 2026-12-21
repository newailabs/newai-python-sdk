"""Core client for NewAI QuantaAlpha Cloud API."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class FactorCandidate:
    """Represents a validated alpha factor emitted by an evolutionary trajectory."""

    name: str
    expression: str
    code: str
    ic: float
    rank_ic: float
    annual_excess_return: float
    max_drawdown: float
    calmar: float
    universe: str = "SP500"
    generation: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def export_qlib(self, output_dir: str | os.PathLike[str]) -> Path:
        """Write the factor Python implementation and metadata manifest to disk."""
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        py_path = target_dir / f"{self.name}.py"
        py_path.write_text(self.code.strip() + "\n", encoding="utf-8")

        meta_path = target_dir / f"{self.name}.meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "name": self.name,
                    "universe": self.universe,
                    "generation": self.generation,
                    "expression": self.expression,
                    "metrics": {
                        "ic": self.ic,
                        "rank_ic": self.rank_ic,
                        "annual_excess_return": self.annual_excess_return,
                        "max_drawdown": self.max_drawdown,
                        "calmar": self.calmar,
                    },
                    **self.metadata,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return py_path


class TrajectoryRun:
    """Handle to an active or completed QuantaAlpha evolutionary trajectory run."""

    def __init__(
        self,
        run_id: str,
        universe: str,
        direction: str,
        candidates: list[FactorCandidate],
    ) -> None:
        self.id = run_id
        self.universe = universe
        self.direction = direction
        self._candidates = candidates

    def stream_validated_factors(self) -> Iterator[FactorCandidate]:
        """Yield validated factor candidates discovered in this trajectory."""
        yield from self._candidates


class _TrajectoriesAPI:
    def __init__(self, client: QuantaClient) -> None:
        self._client = client

    def create(
        self,
        direction: str,
        universe: str = "SP500",
        rounds: int = 5,
        constraints: dict[str, Any] | None = None,
    ) -> TrajectoryRun:
        if not direction or not direction.strip():
            raise ValueError("direction must be a non-empty research hypothesis")
        if rounds < 1 or rounds > 50:
            raise ValueError("rounds must be between 1 and 50")

        payload = {
            "direction": direction.strip(),
            "universe": universe,
            "rounds": rounds,
            "planner_model": self._client.planner_model,
            "coder_model": self._client.coder_model,
            "constraints": constraints or {},
        }

        if self._client.dry_run:
            return self._dry_run_trajectory(universe=universe, direction=direction.strip(), rounds=rounds)

        data = self._client._request("POST", "/v1/trajectories", payload)
        candidates = [
            FactorCandidate(
                name=item["name"],
                expression=item["expression"],
                code=item["code"],
                ic=float(item["ic"]),
                rank_ic=float(item["rank_ic"]),
                annual_excess_return=float(item["annual_excess_return"]),
                max_drawdown=float(item["max_drawdown"]),
                calmar=float(item["calmar"]),
                universe=universe,
                generation=int(item.get("generation", rounds)),
            )
            for item in data.get("factors", [])
        ]
        return TrajectoryRun(
            run_id=str(data.get("id", "trj_live")),
            universe=universe,
            direction=direction.strip(),
            candidates=candidates,
        )

    @staticmethod
    def _dry_run_trajectory(universe: str, direction: str, rounds: int) -> TrajectoryRun:
        sample = FactorCandidate(
            name="alpha_vol_skew_04",
            expression=(
                "Rank(CS_ZScore((Close - VWAP) / (Std(Return, 20) + 1e-6))) "
                "* DecayLinear(Corr(Volume, Log(High / Low), 10), 5)"
            ),
            code=(
                "import numpy as np\n"
                "import pandas as pd\n\n"
                "def alpha_vol_skew_04(df: pd.DataFrame) -> pd.Series:\n"
                '    """Volatility-normalized close-to-VWAP dislocation factor."""\n'
                '    ret = df["close"].pct_change()\n'
                '    vol20 = ret.rolling(20, min_periods=10).std() + 1e-6\n'
                '    disloc = (df["close"] - df["vwap"]) / vol20\n'
                '    log_range = np.log((df["high"] + 1e-6) / (df["low"] + 1e-6))\n'
                '    corr = df["volume"].rolling(10).corr(log_range)\n'
                "    return (disloc * corr).replace([np.inf, -np.inf], np.nan).fillna(0.0)\n"
            ),
            ic=0.1501,
            rank_ic=0.1465,
            annual_excess_return=27.75,
            max_drawdown=-7.98,
            calmar=3.48,
            universe=universe,
            generation=rounds,
            metadata={"dry_run": True, "direction": direction},
        )
        return TrajectoryRun(
            run_id="trj_dry_run_001",
            universe=universe,
            direction=direction,
            candidates=[sample],
        )


class QuantaClient:
    """Client for NewAI QuantaAlpha Cloud (https://newai.ai)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.newai.ai",
        planner_model: str = "bedrock/claude-sonnet",
        coder_model: str = "azure/gpt-4o",
        timeout: int = 60,
        dry_run: bool = False,
    ) -> None:
        self.api_key = api_key or os.environ.get("NEWAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.planner_model = planner_model
        self.coder_model = coder_model
        self.timeout = timeout
        self.dry_run = dry_run
        self.trajectories = _TrajectoriesAPI(self)

        if not self.dry_run and not self.api_key:
            raise ValueError("api_key is required unless dry_run=True (or set NEWAI_API_KEY)")

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.api_key}")
        req.add_header("Content-Type", "application/json")
        req.add_header("Accept", "application/json")
        req.add_header("User-Agent", "newai-python-sdk/0.2.0")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise RuntimeError(f"NewAI API error {exc.code}: {detail}") from exc
