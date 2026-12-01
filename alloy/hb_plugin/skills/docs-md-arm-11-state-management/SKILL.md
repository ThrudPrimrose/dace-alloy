---
name: docs-md-arm-11-state-management
description: "Arm ACLE: State management (vendor documentation for Arm NEON, SVE and SME)."
when: "you need Arm ACLE: State management while writing a kernel for Arm NEON, SVE and SME."
---

# State management

The specification for SME is in
[**Beta** state](#support-levels) and might change or be
extended in the future.

## Introduction

ACLE often uses normal C and C++ objects to represent architectural state.
These objects are passed to intrinsics and returned from intrinsics in
the same way as they would be for a normal function.

For example, ACLE defines an `svbool_t` type to represent the
contents of an SVE predicate register. SVE intrinsics that read
a predicate register have an `svbool_t` argument for that register.
SVE intrinsics that write to a predicate register have an `svbool_t`
return type for that register.

SVE provides 16 predicate registers, but this number is not exposed to
C and C++ code. Instead, the program can have as many `svbool_t` objects
as it needs, and it is the compiler's responsibility to manage the
register allocation.

However, there are some pieces of architectural state for which this
approach is not suitable. For example, [SME's ZA](#za-storage) is a
single piece of storage: there are not multiple ZAs, and so it does
not make sense for a C or C++ function to have multiple ZA objects.
It would also be inefficient to copy state from one ZA object to another.

ACLE models this kind of architectural state using [keyword
attributes](#keyword-attributes) rather than types and objects.
The main purpose of these keyword attributes is to establish the following
binary choices for a given piece of architectural state S:

<span id="shares-state"></span><span id="uses-state"></span>

1.  A function with a given type either shares S with its caller,
    or it does not.

2.  A given function definition either uses S internally, or it does not.

A function definition that shares S with its caller also (implicitly) uses
S internally.

<span id="new-state-scope"></span>

A function definition that uses S internally but does not share S with
its caller is said to create a “new scope” for S.

ACLE uses strings to identify each piece of state that is managed in
this way. The strings are listed in the table below.

<span id="state-strings"></span>

| **String** | **State**          | **State macro**   | **Feature macro**    |
| ---------- | ------------------ | ----------------- | -------------------- |
| `"za"`     | SME's ZA storage   | `__ARM_STATE_ZA`  | `__ARM_FEATURE_SME`  |
| `"zt0"`    | SME2's ZT0         | `__ARM_STATE_ZT0` | `__ARM_FEATURE_SME2` |

For each string, there are two associated macros:

*   a so-called “state macro” that compilers predefine if they recognize
    the string

*   a so-called “feature macro” that compilers predefine if they can compile
    functions that use the state

A compiler that predefines the feature macro must also predefine the
state macro.

For example, `__ARM_STATE_ZA` allows declarations of functions that share ZA.
`__ARM_FEATURE_SME` allows function definitions to use ZA internally.

The strings are case-sensitive. For example, `"za"` cannot be written `"ZA"`.

## Ways of sharing state

ACLE identifies several different ways in which a callee can share
state with its caller. Each one has an associated [keyword
attribute](#keyword-attributes):

*   `__arm_in`: the callee takes the state as input and returns with
    the state unchanged. This is similar to a const reference in C++.

*   `__arm_out`: the callee ignores the incoming state and returns new state.
    This is similar to a function return value.

*   `__arm_inout`: the callee takes the state as input and returns new state.
    This is similar to a non-const reference in C++.

*   `__arm_preserves`: the callee does not read the incoming state and
    returns with the state unchanged.

Each keyword attribute takes a comma-separated list of state strings as
an argument. The list must be non-empty.

For example:

``` c
   void f() __arm_inout("za") __arm_preserves("zt0");
```

says that `f` uses ZA to receive data from callers and to pass data
back to callers. `f` also promises to preserve the contents of ZT0.

A program is [ill-formed](#ill-formed) if a function type has two
attributes that specify different behavior for the same piece of state.
For example, a program is ill-formed if a function type has both
`__arm_in("za")` and `__arm_out("za")`, or both `__arm_in("za")`
and `__arm_inout("za")`.

The same information may be specified multiple times. For example:

``` c
  void f() __arm_in("za", "za") __arm_in("za");
```

is well-formed.

Two function types are incompatible if they handle a piece of
architectural state differently. For example:

``` c
   void f1() __arm_in("za");
   void f2() __arm_out("za");
   void f3() __arm_inout("za");
   void f4() __arm_preserves("za");
   void f5();

   void (*ptr1)() __arm_in("za");
   void (*ptr2)() __arm_out("za");
   void (*ptr3)() __arm_inout("za");
   void (*ptr4)() __arm_preserves("za");
   void (*ptr5)();

   void test() {
     ptr1 = f1;    // OK
     ptr2 = f1;    // Invalid
     ptr3 = f1;    // Invalid
     ptr4 = f1;    // Invalid
     ptr5 = f1;    // Invalid

     ptr1 = f2;    // Invalid
     ptr2 = f2;    // OK
     ptr3 = f2;    // Invalid
     ptr4 = f2;    // Invalid
     ptr5 = f2;    // Invalid

     ptr1 = f3;    // Invalid
     ptr2 = f3;    // Invalid
     ptr3 = f3;    // OK
     ptr4 = f3;    // Invalid
     ptr5 = f3;    // Invalid

     ptr1 = f4;    // Invalid
     ptr2 = f4;    // Invalid
     ptr3 = f4;    // Invalid
     ptr4 = f4;    // OK
     ptr5 = f4;    // Invalid

     ptr1 = f5;    // Invalid
     ptr2 = f5;    // Invalid
     ptr3 = f5;    // Invalid
     ptr4 = f5;    // Invalid
     ptr5 = f5;    // OK
   }
```

`__arm_in` and `__arm_preserves` both guarantee that a function leaves
the contents of the state unchanged on return. Functions are not
[ill-formed](#ill-formed) if they write to such state, but they must ensure
that the cumulative effect of such writes is to leave the state unchanged.

A program is [ill-formed](#ill-formed) if a function that does not [use
state](#uses-state) S contains a call to a function that shares S with
its caller. This is conceptually similar to an undefined variable in
C. For example:

``` c
   void callee() __arm_inout("za");
   void caller() {
     callee(); // Ill-formed, caller does not use ZA
   }
```

If a C or C++ function F [uses state](#uses-state) S internally and calls
a function F2 that does not share S with its callers, the call to F2 has
no effect on F's S state. The compiler must ensure this by [restoring
the old contents of S](#za-implementation-notes) after the call to F2,
if such a restoration is necessary. For example:

``` c
   void za_callee() __arm_inout("za");
   void za_caller() __arm_inout("za") {
     za_callee();
     printf("Here\n"); // Does not change za_caller's ZA state
     za_callee();
   }
```

## `__arm_agnostic`

A function with the `__arm_agnostic` [keyword attribute](#keyword-attributes)
must preserve the architectural state that is specified by its arguments when
such state exists at runtime. The function is otherwise unconcerned with this
state.

The `__arm_agnostic` [keyword attribute](#keyword-attributes) applies to
**function types** and accepts the following arguments:

```"sme_za_state"```

*   This attribute affects the ABI of a function, which must implement an
    [agnostic-ZA interface](#agnostic-za). It is the responsibility of the compiler
    to ensure that the object code of the function honors the ABI requirements.

*   The use of `__arm_agnostic("sme_za_state")` allows writing functions that
    are compatible with ZA state without having to share ZA state with the
    caller, as required by `__arm_preserves`. The use of this attribute
    does not imply that SME is available.

*   It is not valid for a function declaration with
    `__arm_agnostic("sme_za_state")` to [share](#shares-state) PSTATE.ZA state
    with its caller.

## Mapping to the Procedure Call Standard

[[AAPCS64]](#AAPCS64) classifies functions as having one of the following
interfaces:

<span id="private-za"></span>

*   a “private-ZA” interface

*   a “shared-ZA” interface

<span id="agnostic-za"></span>

*   an "agnostic-ZA" interface

If a C or C++ function F forms part of ABI for the object code:

* the object code function has a shared-ZA interface only if at least
  one of the following is true:

  * F shares ZA with its caller

  * F shares ZT0 with its caller

* the object code function has an agnostic-ZA interface only if the type for F
  has an `__arm_agnostic("sme_za_state")` attribute.

All other functions have a private-ZA interface.

## Function definitions

<span id="arm_new"></span>

The [keyword attribute](#keyword-attributes) `__arm_new(...)`
applies to function definitions. It specifies that the function
creates a [new scope](#new-state-scope) for the given state. `...` is a
comma-separated list of [state strings](#state-strings). The list
must be non-empty.

Each piece of state specified by `__arm_new` is zero-initialized.

This attribute does not change a function's binary interface. If the
function forms part of the object code's ABI, that object code function
has the same interface as it would have had without `__arm_new`.

A program is [ill-formed](#ill-formed) if a function definition F
uses `__arm_new` for some state that F also [shares](#shares-state)
with its caller. For example:

``` c
  __arm_new("za") void f1() __arm_in("za") { ... }     // Invalid
  __arm_new("za") void f2() __arm_out("za") { ... }    // Invalid
  __arm_new("za") void f3() __arm_inout("za") { ... }  // Invalid
  __arm_new("za") void f4() __arm_inout("zt0") { ... } // OK
  __arm_new("zt0") void f5() __arm_inout("za") { ... } // OK
```

## Inline assembly

Some ACLE implementations might support the GNU inline asm extension.
For implementations that do, suppose that an inline asm occurs in a
function F that [uses state](#uses-state) S. There are then two
possibilities:

*   S is not an input to the asm and S is not an output from the asm.
    The contents of S immediately after executing the asm's instructions
    are the same as the contents of S immediately before executing the
    instructions. This is the default assumption.

*   S might be an input to the asm, might be an output from the asm,
    and might be changed by the asm's instructions. This is indicated by
    adding S's string to the asm's clobber list. For example, if an asm's
    clobber list includes `"za"`, ZA might be an input to the asm,
    an output from the asm, or something that the asm changes.

If instead the inline asm occurs in a function that does not [use
state](#uses-state) S, the two possibilities are:

*   S is not an input to the asm and S is not an output from the asm.
    The contents of S immediately after executing the asm's instructions
    are the same as the contents of S immediately before executing the
    instructions. This is the default assumption.

*   S is not an input to the asm and S is not an output from the asm.
    However, the contents of S after executing the asm's instructions might
    be different from the contents of S before executing the instructions.
    This is indicated by adding S's string to the asm's clobber list.

    If an asm takes this option for state that is controlled by PSTATE.ZA,
    the asm itself is responsible for handling the [[AAPCS64]](#AAPCS64)
    lazy save scheme.

[[AAPCS64]](#AAPCS64) defines three possible states for ZA:
“off”, “dormant” or “active”. These states describe the values
of two things:

*   the PSTATE.ZA bit

*   the TPIDR2_EL0 register

ZA is guaranteed to be active on entry to an inline asm A in a
function F if at least one of the following is true:

*   F [uses `"za"`](#uses-state) and A's clobber list includes `"za"`.

*   F [uses `"zt0"`](#uses-state) and A's clobber list includes `"zt0"`.

Otherwise, ZA can be in any state on entry to A if at least one of the
following is true:

*   F [uses](#uses-state) `"za"`.

*   F [uses](#uses-state) `"zt0"`.

*   F's type has an [`__arm_agnostic("sme_za_state")` attribute](#agnostic-za)
    and A's clobber-list includes neither `"za"` nor `"zt0"`.

Otherwise, ZA can be off or dormant on entry to A, in the same way as if F were
to call what the [[AAPCS64]](#AAPCS64) describes as a "private-ZA" function.

If ZA is active on entry to A then A's instructions must ensure that
ZA is also active when the asm finishes.

Similarly, if ZA is off on entry to A then A's instructions must ensure
that ZA is off when the asm finishes.

If ZA is dormant on entry to A and A's clobber list does not include `"za"`,
A's instructions must ensure that ZA is dormant when the asm finishes.

Otherwise, if ZA is dormant on entry to A and A's clobber list
includes `"za"`, A's instructions can leave ZA unchanged or in
the off state (A's choice).  In the latter case, A's instructions
must commit the lazy save that was pending on entry to A.

The table below summarizes the possible ZA states on entry to an
inline asm A in a function F. It also specifies what the state
is required to be when A finishes; it is the asm's responsibility
to ensure this. Since PSTATE.ZA controls both ZA and ZT0, the rules
depend on ZT0 as well as ZA.

| **ZA state before A** | **ZA state after A** | **Possible if…**                       |
| --------------------- | -------------------- | -------------------------------------- |
| off                   | off                  | F's uses and A's clobbers are disjoint |
| dormant               | dormant              | " " "                                  |
| dormant               | off                  | " " ", and A clobbers `"za"`           |
| active                | active               | F uses `"za"` and/or `"zt0"`, or       |
|                       |                      | F's type has an                        |
|                       |                      | `__arm_agnostic("sme_za_state")`       |
|                       |                      | attribute with A's clobber-list        |
|                       |                      | including neither `"za"` nor `"zt0"`   |

The [`__ARM_STATE` macros](#state-strings) indicate whether a compiler
is guaranteed to support a particular clobber string. For example,
the following code is a safe way to indicate that an asm might commit
a lazy ZA save:

``` c
  // Function foo doesn't use ZA or ZT0.
  void foo() {
    ...
    asm volatile("bl something"
                 ::: ...call-clobbered registers...
#ifdef __ARM_STATE_ZA
                     , "za"
#endif
                );
    ...
  }
```

## Implementation notes

<span id="za-implementation-notes"></span>

A piece of state S can be said to be “live” at a point P during the
execution of a function F if:

*   F [uses](#uses-state) S; and

*   a random, exogenous change to S at P could change the behavior
    of the program.

If S is live before a call from F to a function F2 that does not share S
with its caller, the compiler must arrange for S to be preserved around
the call to F2. One way to do this is to save S before the call and
restore it afterwards. However, if S is ZA and F2 is a private-ZA
function, the compiler can instead make use of the lazy-save scheme
described in [[AAPCS64]](#AAPCS64).

For example, the code below shows a function that uses ZA and ZT0
internally. The comments describe when ZA should be saved and restored:

``` c
  void f_shares_zt0() __arm_inout("zt0");
  void f_shares_za() __arm_inout("za");
  void f_private();

  void setup_za() __arm_out("za");
  void use_za() __arm_in("za");

  __arm_new("za", "zt0") void test() {
    f_private();     // ZA is not live, no save necessary

    setup_za();      // ZA is live after this call
    f_shares_zt0();  // The compiler should save and restore ZA
                     // around the call ("caller-save")
    f_shares_za();   // ZA is live before and after this call
    f_private();     // The compiler should preserve ZA across the call
                     // It can use the lazy-save mechanism
    use_za();        // ZA is no longer live after this call

    f_private();     // ZA is not live, no save necessary
  }
```

ZT0 cannot be saved lazily, so if ZT0 is live before a call to a
function that does not share ZT0, the compiler must save and restore
ZT0 around the call. For example:

``` c
  void setup_zt0() __arm_out("zt0");
  void use_zt0() __arm_in("zt0");
  void f_private();

  __arm_new("zt0") void test() {
    f_private();     // ZT0 is not live, no save necessary

    setup_zt0();     // ZT0 is live after this call
    f_private();     // The compiler should save and restore ZT0
                     // around the call ("caller-save")
    use_zt0();       // ZT0 is no longer live after this call

    f_private();     // ZT0 is not live, no save necessary
  }
```
