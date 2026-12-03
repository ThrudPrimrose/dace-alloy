Two tools besides the file tools. `ask` is the Alloy ISA lookup (checked instruction facts per target); each answer is
capped at 400 lines; start with `ask isas` and `ask --help`. `build_check` compiles and links your folder's kernel.hip into
the fixed host with the build line of SPEC.md and answers "build ok" or the compiler's errors; it does not run the
kernel. Use both as often as you like.

    ask lookup hip OP DTYPE      # a HIP row: the code to write, the build line, its checked error
    ask ask gfx942 OP --a ...    # a request with operands on gfx942 (mma, copy, wait, vector ops)
    ask model gfx942               # the machine: memories, units, and gfx942's spelling of each operation
    ask limits gfx942 --dynamic B  # LDS budget: fits, or over by how much
    ask ops                        # the operations
    build_check                    # compile and link kernel.hip only
