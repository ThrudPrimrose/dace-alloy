Two tools besides the file tools. `docs` reads the vendor documentation (Intel's intrinsics guide and the x86 vector ISA pages (AVX-512), as section-indexed
pages); each answer is capped at 400 lines. `build_check` compiles and links your folder's kernel.c into the fixed host
with the build line of SPEC.md and answers "build ok" or the compiler's errors; it does not run the kernel. Use both
as often as you like.

    docs grep PATTERN [DIR]      # extended regex over the pages, or one folder of them
    docs read PATH [FROM [TO]]   # a file, or lines FROM..TO
    docs ls [DIR]
    build_check                  # compile and link kernel.c only
