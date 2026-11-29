"""Explicit function tools and their validated JSON arguments."""

import inspect
import json
import re
from collections.abc import Callable
from copy import deepcopy
from typing import Any, overload

from pydantic import ConfigDict, Field, TypeAdapter, create_model

from .exceptions import ToolDefinitionError

_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _description(fn: Callable[..., Any], explicit: str | None) -> str:
    if explicit is not None:
        if not isinstance(explicit, str):
            raise ToolDefinitionError("Tool description must be text.")
        result = " ".join(explicit.split())
    else:
        doc = inspect.getdoc(fn) or ""
        result = " ".join(doc.split("\n\n", 1)[0].split())
    if not result:
        raise ToolDefinitionError("Tool description is required.")
    return result


def _parameter_descriptions(fn: Callable[..., Any]) -> dict[str, str]:
    lines = (inspect.getdoc(fn) or "").splitlines()
    result: dict[str, str] = {}
    in_args = False
    current: str | None = None
    for line in lines:
        stripped = line.strip()
        if stripped == "Args:":
            in_args = True
            continue
        if not in_args:
            continue
        if stripped and not line[:1].isspace():
            break
        match = re.match(r"^\s+([A-Za-z_]\w*):\s*(.*)$", line)
        if match:
            current = match.group(1)
            result[current] = match.group(2)
        elif current and stripped:
            result[current] += " " + stripped
    return {name: " ".join(value.split()) for name, value in result.items()}


class Tool:
    """A decorated function with stable metadata and a prepared input validator."""

    __slots__ = ("_fn", "_name", "_description", "_parameters", "_model", "_is_async")

    def __init__(
        self, fn: Callable[..., Any], *, name: str | None = None, description: str | None = None
    ) -> None:
        if (
            not inspect.isfunction(fn)
            or inspect.isgeneratorfunction(fn)
            or inspect.isasyncgenfunction(fn)
        ):
            raise ToolDefinitionError("Tools must be ordinary functions or async functions.")
        chosen = fn.__name__ if name is None else name
        if not isinstance(chosen, str) or not _NAME.fullmatch(chosen):
            raise ToolDefinitionError("Tool name must contain 1–64 letters, digits, '_' or '-'.")
        self._name = chosen
        self._description = _description(fn, description)
        signature = inspect.signature(fn)
        try:
            annotations = inspect.get_annotations(fn, eval_str=True)
        except (NameError, TypeError, ValueError) as error:
            raise ToolDefinitionError("Tool annotations could not be resolved.") from error
        docs = _parameter_descriptions(fn)
        fields: dict[str, Any] = {}
        for parameter in signature.parameters.values():
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                raise ToolDefinitionError("Tool parameters must be named and fixed.")
            if parameter.name not in annotations:
                raise ToolDefinitionError("Every tool parameter needs a type annotation.")
            default = ... if parameter.default is parameter.empty else parameter.default
            if default is not ...:
                try:
                    encoded = TypeAdapter(annotations[parameter.name]).dump_python(
                        default, mode="json"
                    )
                    json.dumps(encoded, allow_nan=False)
                except Exception as error:
                    raise ToolDefinitionError("Tool parameter default is unsupported.") from error
            fields[parameter.name] = (
                annotations[parameter.name],
                Field(default, description=docs.get(parameter.name)),
            )
        try:
            model = create_model(
                f"{chosen}Arguments", __config__=ConfigDict(extra="forbid"), **fields
            )
            schema = model.model_json_schema()
        except Exception as error:
            raise ToolDefinitionError("Tool parameter schema could not be generated.") from error
        schema.pop("title", None)
        for property_schema in schema.get("properties", {}).values():
            property_schema.pop("title", None)
        schema.setdefault("required", [])
        schema["additionalProperties"] = False
        self._fn = fn
        self._model = model
        self._parameters = schema
        self._is_async = inspect.iscoroutinefunction(fn)

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def parameters(self) -> dict[str, Any]:
        return deepcopy(self._parameters)

    @property
    def is_async(self) -> bool:
        return self._is_async

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)

    def __repr__(self) -> str:
        return "Tool()"

    def _validate(self, value: dict[str, Any]) -> dict[str, Any]:
        validated = self._model.model_validate(value)
        return {name: getattr(validated, name) for name in self._model.model_fields}


@overload
def tool(fn: Callable[..., Any], /) -> Tool: ...


@overload
def tool(
    *, name: str | None = None, description: str | None = None
) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(
    fn: Callable[..., Any] | None = None, *, name: str | None = None, description: str | None = None
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    if fn is not None:
        return Tool(fn, name=name, description=description)

    def decorate(inner: Callable[..., Any]) -> Tool:
        return Tool(inner, name=name, description=description)

    return decorate
