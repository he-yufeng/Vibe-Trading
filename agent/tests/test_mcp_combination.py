"""Factor combination round-trips through the real registry and MCP protocol."""

from src.product.tool_policy import ToolPolicy
from src.config.accessor import get_env_config


import asyncio
import json

import numpy as np
import pytest
from fastmcp import Client

import mcp_server
from src.tools import build_registry


def test_factor_combination_without_shell_tools_over_mcp(monkeypatch):
    registry = build_registry(policy=ToolPolicy.from_config(get_env_config()), include_shell_tools=False)
    monkeypatch.setattr(mcp_server, "_registry", registry)
    rng = np.random.default_rng(2210)
    dates = ["2026-10-19", "2026-10-20", "2026-10-21"]
    columns = [f"asset{i}" for i in range(8)]

    def panel(values):
        return {
            "__dataframe__": {
                "index": dates,
                "columns": columns,
                "data": np.asarray(values).tolist(),
            }
        }

    first = rng.normal(size=(len(dates), len(columns)))
    second = rng.normal(size=(len(dates), len(columns)))
    args = {
        "action": "call",
        "module": "combination",
        "function": "combine_factors",
        "kwargs": {
            "panels": {"momentum": panel(first), "value": panel(second)},
            "method": "equal",
        },
    }

    async def run():
        async with Client(mcp_server.mcp) as client:
            expected = json.loads(registry.execute("quantlib_call", args))
            response = await client.call_tool("quantlib_call", args)
            actual = json.loads(response.content[0].text)
            ref = actual.pop("_result_file")
            from pathlib import Path
            assert json.loads(Path(ref["path"]).read_text()) == expected
            assert actual == expected
            assert actual["ok"]
            result = actual["result"]
            assert set(result) == {"composite", "weights", "diagnostics", "method"}
            composite = result["composite"]["__dataframe__"]
            assert composite["columns"] == columns
            assert len(composite["data"]) == len(dates)
            weights = result["weights"]["__dataframe__"]
            assert weights["columns"] == ["momentum", "value"]
            assert result["diagnostics"]["n_factors"] == 2

    asyncio.run(run())


def test_non_iso_string_dates_keep_early_weights_over_mcp(monkeypatch):
    registry = build_registry(
        policy=ToolPolicy.from_config(get_env_config()), include_shell_tools=False
    )
    monkeypatch.setattr(mcp_server, "_registry", registry)
    dates = [f"2024/1/{day}" for day in range(1, 14)]
    columns = [f"s{i}" for i in range(6)]
    factor = np.tile(np.arange(1.0, 7.0), (13, 1))
    other = factor[:, [1, 2, 0, 4, 5, 3]]
    returns = factor * 0.01 + np.random.default_rng(17).normal(0, 0.02, factor.shape)

    def panel(values):
        return {
            "__dataframe__": {
                "index": dates,
                "columns": columns,
                "data": np.asarray(values).tolist(),
            }
        }

    def args(return_values):
        return {
            "action": "call",
            "module": "combination",
            "function": "combine_factors",
            "kwargs": {
                "panels": {"factor": panel(factor), "permuted": panel(other)},
                "returns": panel(return_values),
                "method": "ic",
                "min_periods": 2,
                "standardize": False,
            },
        }

    changed = returns.copy()
    changed[-2:] *= -3

    async def run():
        async with Client(mcp_server.mcp) as client:
            baseline_response = await client.call_tool("quantlib_call", args(returns))
            altered_response = await client.call_tool("quantlib_call", args(changed))

        baseline = json.loads(baseline_response.content[0].text)
        altered = json.loads(altered_response.content[0].text)
        assert baseline["ok"] and altered["ok"]
        baseline_weights = baseline["result"]["weights"]["__dataframe__"]
        altered_weights = altered["result"]["weights"]["__dataframe__"]
        assert baseline_weights["index"] == altered_weights["index"] == dates
        assert baseline_weights["data"][2:6] == altered_weights["data"][2:6]
        assert baseline_weights["data"][-1] != altered_weights["data"][-1]

    asyncio.run(run())


@pytest.mark.parametrize("method", ["ic", "icir"])
def test_lexically_monotonic_non_iso_union_keeps_earlier_scores_over_mcp(
    monkeypatch, method
):
    registry = build_registry(
        policy=ToolPolicy.from_config(get_env_config()), include_shell_tools=False
    )
    monkeypatch.setattr(mcp_server, "_registry", registry)
    dates = [f"2024/1/{day}" for day in range(2, 14)]
    late_dates = dates[8:]
    output_index = late_dates + dates[:8]
    columns = [f"s{i}" for i in range(6)]
    factor = np.tile(np.arange(1.0, 7.0), (12, 1))
    returns = factor * 0.01
    returns[1::2, -2:] = returns[1::2, [-1, -2]]

    def panel(labels, values):
        return {
            "__dataframe__": {
                "index": labels,
                "columns": columns,
                "data": np.asarray(values).tolist(),
            }
        }

    def args(return_values):
        return {
            "action": "call",
            "module": "combination",
            "function": "combine_factors",
            "kwargs": {
                "panels": {
                    "late": panel(late_dates, factor[8:]),
                    "full": panel(dates, factor),
                },
                "returns": panel(dates, return_values),
                "method": method,
                "min_periods": 2,
                "standardize": False,
            },
        }

    changed = returns.copy()
    changed[8:] *= -1

    async def run():
        async with Client(mcp_server.mcp) as client:
            baseline_response = await client.call_tool("quantlib_call", args(returns))
            altered_response = await client.call_tool("quantlib_call", args(changed))
        baseline = json.loads(baseline_response.content[0].text)
        altered = json.loads(altered_response.content[0].text)
        assert baseline["ok"] and altered["ok"]
        for name in ("weights", "composite"):
            before = baseline["result"][name]["__dataframe__"]
            after = altered["result"][name]["__dataframe__"]
            assert before["index"] == after["index"] == output_index
            positions = [output_index.index(dates[n]) for n in (2, 3)]
            for position in positions:
                assert all(
                    isinstance(value, (int, float))
                    for value in before["data"][position]
                )
                assert before["data"][position] == after["data"][position]
            assert (
                before["data"][output_index.index(dates[-1])]
                != after["data"][output_index.index(dates[-1])]
            )

    asyncio.run(run())
