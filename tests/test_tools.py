"""C1-C6: public tool declaration and schema behavior."""

from enum import Enum

import pytest
from pydantic import BaseModel

from legion import Tool, ToolDefinitionError, tool


class Color(str, Enum):
    RED = "red"


class Item(BaseModel):
    count: int


def test_C1_C2_tool_metadata():
    @tool
    def add(a: int, b: int = 2) -> int:
        """Add numbers.

        Args:
            a: First number.
            b: Second number.
        """
        return a + b

    assert isinstance(add, Tool)
    assert add.name == "add"
    assert add.description == "Add numbers."
    assert add.parameters["type"] == "object"
    assert add.parameters["required"] == ["a"]
    assert add.parameters["properties"]["a"]["description"] == "First number."
    assert add.parameters["properties"]["b"]["description"] == "Second number."
    assert add(3) == 5

    def sum_values(a: int, b: int) -> int:
        return a + b

    overridden = tool(name="sum", description="Compute sum.")(sum_values)
    assert overridden.name == "sum" and overridden.description == "Compute sum."
    with pytest.raises(AttributeError):
        add.name = "other"
    schema = add.parameters
    schema["properties"]["a"]["type"] = "string"
    assert add.parameters["properties"]["a"]["type"] == "integer"


def test_C3_C4_rich_schema():
    @tool
    def select(
        color: Color,
        item: Item,
        values: list[int],
        mapping: dict[str, int],
        choice: int | None = None,
    ) -> str:
        """Select an item.

        Args:
            color: Requested color.
            item: Item details.
        """
        return "ok"

    schema = select.parameters
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"color", "item", "values", "mapping"}
    assert "choice" not in schema["required"]
    assert "title" not in schema
    assert all("title" not in value for value in schema["properties"].values())
    assert schema["properties"]["color"]["description"] == "Requested color."
    assert "$defs" in schema


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x,
        lambda *args: 1,
        lambda **kwargs: 1,
    ],
)
def test_C5_bad_definition(fn):
    with pytest.raises(ToolDefinitionError):
        tool(fn)


def test_C5_bad_name_and_positional_only():
    def positional(x: int, /) -> int:
        """Return x."""
        return x

    with pytest.raises(ToolDefinitionError):
        tool(positional)
    with pytest.raises(ToolDefinitionError):
        tool(name="bad name", description="x")(lambda x: x)


async def test_C6_async_direct_call():
    @tool
    async def fetch(x: int) -> int:
        """Fetch a value."""
        return x + 1

    assert fetch.is_async
    assert await fetch(2) == 3
