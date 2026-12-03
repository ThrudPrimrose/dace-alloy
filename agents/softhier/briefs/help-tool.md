Two tools besides the file tools. `ask` is the Alloy ISA lookup (checked instruction facts per target); each answer is
capped at 400 lines; start with `ask isas` and `ask --help`. `build_check` compiles your folder's kernel.c with the
SoftHier SDK and answers "build ok" or the compiler's errors; it does not run the kernel. Use both as often as you
like.

    ask lookup softhier OP DTYPE   # a SoftHier row: the C to call, the build line, its checked error
    ask ask softhier OP --x ...    # a request with operands (mma, copy, wait, vector ops)
    ask model softhier             # the machine: memories, units, and SoftHier's spelling of each operation
    ask limits softhier --static B # TCDM budget: fits, or over by how much
    ask ops                        # the operations
    build_check                    # compile kernel.c only
