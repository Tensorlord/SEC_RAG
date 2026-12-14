"""The home directory of the user: where the per-user files live."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from sec_rag_client.user_home import HomeDirectoryError, home_directory

HOME_VARIABLE = "USERPROFILE" if os.name == "nt" else "HOME"


def test_the_home_variable_of_the_platform_is_used(tmp_path):
    other = "HOME" if os.name == "nt" else "USERPROFILE"

    assert home_directory({HOME_VARIABLE: str(tmp_path), other: "/ignored"}) == tmp_path


def test_without_the_variable_the_platform_home_is_used(isolated_home):
    assert home_directory({}) == Path(isolated_home)


def test_an_empty_variable_falls_back_to_the_platform_home(isolated_home):
    assert home_directory({HOME_VARIABLE: ""}) == Path(isolated_home)


def test_a_relative_home_is_refused_without_naming_its_value():
    with pytest.raises(HomeDirectoryError) as raised:
        home_directory({HOME_VARIABLE: "relative/secret-dir"})

    assert HOME_VARIABLE in str(raised.value)
    assert "secret-dir" not in str(raised.value)
