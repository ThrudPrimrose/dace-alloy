# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sphinx configuration for Alloy documentation (aligned with DaCe's doc style)."""

import importlib.metadata
import logging as _logging
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "DaCe Alloy"
copyright = "2026, Scalable Parallel Computing Laboratory, ETH Zurich"
author = "Scalable Parallel Computing Laboratory, ETH Zurich and the Alloy authors"

try:
    release = importlib.metadata.version("dace-alloy")
except importlib.metadata.PackageNotFoundError:
    release = "0.2.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx_autodoc_typehints",
    "sphinx.ext.mathjax",
    "sphinx_rtd_theme",
]

autodoc_mock_imports = ["mcp", "hpcagent_bench", "hpcagent_agent", "cupy", "ttnn", "torch"]


class _SympyClassVarForwardRefFilter(_logging.Filter):
    _signature = "name 'ClassVar' is not defined"

    def filter(self, record: _logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return self._signature not in msg


_filter = _SympyClassVarForwardRefFilter()
for _name in ("sphinx", "sphinx_autodoc_typehints"):
    _logging.getLogger(_name).addFilter(_filter)

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
master_doc = "index"
numfig = True

rst_prolog = """
.. role:: pycode(code)
  :language: python
  :class: code-literal

"""
