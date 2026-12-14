"""Strict JSON documents: parse, validate against a model, and name the field that is wrong.

A rejection names the document and the field. It never repeats a value of the document, so
that a secret put into a wrong place is not printed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any, TypeVar

from pydantic import AfterValidator, BaseModel, Field, ValidationError

from sec_rag.errors import ConfigurationError


class InvalidDocument(ConfigurationError):
    """A document that cannot be used."""


class _DuplicateKey(ValueError):
    pass


def _not_blank(text: str) -> str:
    if not text.strip():
        raise ValueError("must not be blank")
    return text


Text = Annotated[str, AfterValidator(_not_blank)]
# The ``version`` field of a document in its first format. A literal 1 would also accept true.
FirstVersion = Annotated[int, Field(ge=1, le=1)]


def _not_empty(values):
    if not values:
        raise ValueError("must not be empty")
    return values


# For lists and objects. A length constraint would also be reported, misleadingly, for a list
# whose entries are wrong.
NonEmpty = AfterValidator(_not_empty)


def distinct(values: tuple) -> tuple:
    """Field validator body: the entries of a list must differ from each other."""
    if len(set(values)) != len(values):
        raise ValueError("entries must not repeat")
    return values


_Model = TypeVar("_Model", bound=BaseModel)


def read_text(path: Path, error: type[InvalidDocument]) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        raise error(f"cannot read {path} as UTF-8 text") from None


def replace_text(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` as UTF-8; an interrupted write leaves the earlier file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def parse_document(
    model: type[_Model], text: str, document: str, error: type[InvalidDocument]
) -> tuple[_Model, Any]:
    """The validated model of one JSON document, and the document as parsed JSON."""
    try:
        content = json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except json.JSONDecodeError as failure:
        raise error(
            f"{document}: invalid JSON at line {failure.lineno}, column {failure.colno}"
        ) from None
    except _DuplicateKey as failure:
        raise error(f"{document}: the key {failure} occurs twice in one object") from None
    except (ValueError, RecursionError):
        raise error(f"{document}: invalid JSON") from None
    try:
        return model.model_validate_json(text, strict=True), content
    except ValidationError as failure:
        raise error(f"{document}: {describe_errors(failure)}") from None


def describe_errors(failure: ValidationError, prefix: str = "") -> str:
    """Every problem of a validation failure as ``field: problem``, without any input value."""
    problems = []
    for item in failure.errors(include_url=False, include_input=False):
        location = [prefix] if prefix else []
        location += [str(part) for part in item["loc"]]
        message = item["msg"].removeprefix("Value error, ")
        # The message pydantic writes for an unknown tag repeats the tag, which is input.
        if item["type"] in ("union_tag_invalid", "union_tag_not_found"):
            location.append(item["ctx"]["discriminator"].strip("'"))
            if item["type"] == "union_tag_invalid":
                message = f"unknown value, expected one of {item['ctx']['expected_tags']}"
            else:
                message = "Field required"
        field = ".".join(location)
        problems.append(f"{field}: {message}" if field else message)
    return "; ".join(problems)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        keys = [key for key, _ in pairs]
        raise _DuplicateKey(next(key for key in keys if keys.count(key) > 1))
    return result


def _reject_constant(_: str) -> None:
    raise ValueError("not a JSON number")
