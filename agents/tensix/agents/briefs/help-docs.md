<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

One tool: `docs`, read access to the section-indexed tt-metal v0.63.0 documentation (start with
`docs-md-tensix-00-index/SKILL.md` for chapter names and line numbers; tt-llk matches v0.63.0). Use it as often as
you like; each answer is capped at 400 lines (pass `FROM` and `TO` for paginated windows).

    docs grep PATTERN [DIR]      # extended regex over the docs pages, or one folder of them
    docs read PATH [FROM [TO]]   # a file, or paginated lines FROM..TO
    docs ls [DIR]
