<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

Two tools besides the file tools (when `build_check` is mounted). `docs` reads the section-indexed tt-metal v0.63.0
documentation (start with `docs-md-tensix-00-index/SKILL.md` for chapter names and line numbers; tt-llk matches
v0.63.0); each answer is capped at 400 lines (pass `FROM` and `TO` for paginated windows). `build_check` validates
`config.json` and statically cross-compiles `reader.cpp`, `writer.cpp`, and `compute.cpp` against tt-metal v0.63.0 /
tt-llk for Blackhole (no device execution). Use both as often as you like.

    docs grep PATTERN [DIR]      # extended regex over the docs pages, or one folder of them
    docs read PATH [FROM [TO]]   # a file, or paginated lines FROM..TO
    docs ls [DIR]
    build_check                  # offline compile check only (no run)
