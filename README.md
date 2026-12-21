# NewAI Python SDK (`newai-sdk`)

Official zero-dependency Python client for **[NewAI QuantaAlpha Cloud](https://newai.ai)** — launch evolutionary LLM alpha factor trajectories, validate symbolic AST constraints, and export Qlib-compatible factor files.

## Installation

```bash
pip install git+https://github.com/newailabs/newai-python-sdk.git
```

## Quick Start

```python
from newai import QuantaClient

client = QuantaClient(
    api_key="nai_live_...",
    planner_model="bedrock/claude-sonnet",
    coder_model="azure/gpt-4o",
)

run = client.trajectories.create(
    direction="Intraday volume-price divergence during volatility regime shifts",
    universe="SP500",
    rounds=5,
    constraints={
        "max_ast_depth": 6,
        "min_rank_ic": 0.08,
        "neutralize": ["sector", "market_cap"],
    },
)

for candidate in run.stream_validated_factors():
    print(candidate.name, candidate.ic, candidate.calmar)
    candidate.export_qlib("./factors/")
```

## Local Dry-Run Mode

You can validate your workflow and export sample Qlib factor templates locally without an API key by passing `dry_run=True`:

```python
client = QuantaClient(dry_run=True)
run = client.trajectories.create(
    direction="Volatility-normalized orderflow skewness",
    universe="SP500",
    rounds=5,
)
for factor in run.stream_validated_factors():
    print(factor.name, factor.ic, factor.rank_ic)
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT © 2026 NewAI Labs (Beijing Mojie Future Technology Co., Ltd.) · [https://newai.ai](https://newai.ai)
