from __future__ import annotations

import pytest

from handos.hid.base import AbstractHID


def test_abstract_hid_cannot_instantiate():
    with pytest.raises(TypeError):
        AbstractHID()  # abstract methods unimplemented
