<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

Two tools besides the file tools (when `build_check` is mounted). `ask` is the Alloy ISA lookup (checked instruction
facts per target); each answer is capped at 400 lines; start with `ask isas` and `ask --help`. `build_check` validates
`config.json` and statically cross-compiles `reader.cpp`, `writer.cpp`, and `compute.cpp` against tt-metal v0.63.0 /
tt-llk for Blackhole (no device execution). Use both as often as you like.

    ask lookup tensix OP DTYPE   # a Tensix row: init and call per tt-metal version, includes, checked error
    ask ask tensix OP --x ...    # a request with operands
    ask model tensix             # the machine: memories, units, and Tensix's spelling of each operation
    ask limits tensix --static B # L1 and circular-buffer budget; B bytes: fits, or over by how much
    ask reverse matmul_tiles     # a tt-metal 0.63 call: its exact signature, header, and inits
    ask ops                      # the operations
    build_check                  # offline compile check only (no run)
