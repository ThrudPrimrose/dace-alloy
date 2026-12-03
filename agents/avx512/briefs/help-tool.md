Two tools besides the file tools. `ask` is the Alloy ISA lookup (checked instruction facts per target); each answer is
capped at 400 lines; start with `ask isas` and `ask --help`. `build_check` compiles and links your folder's kernel.c into
the fixed host with the build line of SPEC.md and answers "build ok" or the compiler's errors; it does not run the
kernel. Use both as often as you like.

    ask lookup avx512 OP DTYPE   # an AVX-512 row: the code to write, the build line, its checked error
    ask ask avx512 OP --x ...    # a request with operands (mma, copy, wait, vector ops)
    ask model avx512               # the machine: registers and memory, and AVX-512's spelling of each operation
    ask ops                        # the operations
    build_check                    # compile and link kernel.c only
