# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sphinx configuration for Alloy documentation (aligned with DaCe's doc style)."""

import importlib.metadata
import logging
import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "DaCe Alloy"
copyright = "2026, Scalable Parallel Computing Laboratory, ETH Zurich"
author = "Scalable Parallel Computing Laboratory, ETH Zurich and the Alloy authors"
release = importlib.metadata.version("dace-alloy")

extensions = [
    "sphinx.ext.autodoc",
    "sphinx_autodoc_typehints",
    "sphinx.ext.mathjax",
    "sphinx_rtd_theme",
]

autodoc_mock_imports = ["mcp", "hpcagent_bench", "hpcagent_agent", "cupy", "ttnn", "torch"]


class SympyClassVarFilter(logging.Filter):
    """Drops the warning sphinx_autodoc_typehints gives on SymPy's unresolvable ``ClassVar`` forward reference."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "name 'ClassVar' is not defined" not in record.getMessage()


for logger in ("sphinx", "sphinx_autodoc_typehints"):
    logging.getLogger(logger).addFilter(SympyClassVarFilter())

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
master_doc = "index"
numfig = True

rst_prolog = """
.. role:: pycode(code)
  :language: python
  :class: code-literal

"""
