Two tools besides the file tools. `ask` is the Alloy ISA lookup (checked instruction facts per target); each answer is
capped at 400 lines; start with `ask isas` and `ask --help`. `build_check` compiles and links your folder's kernel.cu into
the fixed host with the build line of SPEC.md and answers "build ok" or the compiler's errors; it does not run the
kernel. Use both as often as you like.

    ask lookup cuda OP DTYPE    # a CUDA row: the code to write, the build line, its checked error
    ask ask sm90 OP --a ...     # a request with operands on sm_90a (mma, copy, wait, vector ops)
    ask model sm90                 # the machine: memories, units, and sm90's spelling of each operation
    ask limits sm90 --dynamic B    # shared-memory budget (static, dynamic, opt-in): fits, or over by how much
    ask ops                        # the operations
    build_check                    # compile and link kernel.cu only
