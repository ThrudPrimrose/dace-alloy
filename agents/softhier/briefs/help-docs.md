Two tools besides the file tools. `docs` reads the SoftHier vendor documentation (softhier-sdk's README.md and runtime
headers at the pinned commit, and the RISC-V V extension 1.0 spec); each answer is capped at 400 lines. `build_check`
compiles your folder's kernel.c with the SoftHier SDK and answers "build ok" or the compiler's errors; it does not run
the kernel. Use both as often as you like.

    docs grep PATTERN [DIR]      # extended regex over the pages, or one folder of them
    docs read PATH [FROM [TO]]   # a file, or lines FROM..TO
    docs ls [DIR]
    build_check                  # compile kernel.c only
