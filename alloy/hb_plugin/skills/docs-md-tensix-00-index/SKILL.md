---
name: docs-md-tensix-00-index
description: "The index of the Tenstorrent Tensix (tt-metal v0.63.0) vendor documentation: each page's sections and their line numbers."
when: "you look for a section of the Tenstorrent Tensix (tt-metal v0.63.0) documentation, before reading a page."
---

<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Tenstorrent Tensix (tt-metal v0.63.0) documentation: index

The 3 pages below are the vendor documentation for Tenstorrent Tensix (tt-metal v0.63.0), one chapter each. A page is the skill
of its name: the benchmark stages it as `skills/<name>.md`, a docs tree holds it as `<name>/SKILL.md`; both
are the same text, so `L<n>` is line n of either (`docs read <name>/SKILL.md FROM TO`, or a read from that line).
Each line is a section and the sections under it.

## tt-metal-compute-api (8356 lines)
- L9 tt_metal/include/compute_kernel_api.h
- L776 tt_metal/include/compute_kernel_api/add_int_sfpu.h
- L835 tt_metal/include/compute_kernel_api/bcast.h
- L1225 tt_metal/include/compute_kernel_api/binary_bitwise_sfpu.h
- L1317 tt_metal/include/compute_kernel_api/binary_max_min.h
- L1442 tt_metal/include/compute_kernel_api/binary_shift.h
- L1569 tt_metal/include/compute_kernel_api/blank.h
- L1591 tt_metal/include/compute_kernel_api/cb_api.h
- L1765 tt_metal/include/compute_kernel_api/common.h
- L1905 tt_metal/include/compute_kernel_api/common_globals.h
- L1947 tt_metal/include/compute_kernel_api/compute_kernel_hw_startup.h
- L2022 tt_metal/include/compute_kernel_api/copy_dest_values.h
- L2066 tt_metal/include/compute_kernel_api/cumsum.h
- L2118 tt_metal/include/compute_kernel_api/eltwise_binary.h
- L2357 tt_metal/include/compute_kernel_api/eltwise_binary_sfpu.h
- L2442 tt_metal/include/compute_kernel_api/eltwise_unary/activations.h
- L2554 tt_metal/include/compute_kernel_api/eltwise_unary/binop_with_scalar.h
- L2616 tt_metal/include/compute_kernel_api/eltwise_unary/bitwise_and.h
- L2663 tt_metal/include/compute_kernel_api/eltwise_unary/bitwise_not.h
- L2707 tt_metal/include/compute_kernel_api/eltwise_unary/bitwise_or.h
- L2754 tt_metal/include/compute_kernel_api/eltwise_unary/bitwise_xor.h
- L2801 tt_metal/include/compute_kernel_api/eltwise_unary/clamp.h
- L2867 tt_metal/include/compute_kernel_api/eltwise_unary/comp.h
- L3448 tt_metal/include/compute_kernel_api/eltwise_unary/dropout.h
- L3496 tt_metal/include/compute_kernel_api/eltwise_unary/eltwise_unary.h
- L3552 tt_metal/include/compute_kernel_api/eltwise_unary/elu.h
- L3597 tt_metal/include/compute_kernel_api/eltwise_unary/erf_erfc.h
- L3677 tt_metal/include/compute_kernel_api/eltwise_unary/erfinv.h
- L3719 tt_metal/include/compute_kernel_api/eltwise_unary/exp.h
- L3794 tt_metal/include/compute_kernel_api/eltwise_unary/fill.h
- L3859 tt_metal/include/compute_kernel_api/eltwise_unary/fmod.h
- L3909 tt_metal/include/compute_kernel_api/eltwise_unary/gelu.h
- L3960 tt_metal/include/compute_kernel_api/eltwise_unary/hardtanh.h
- L4008 tt_metal/include/compute_kernel_api/eltwise_unary/i0.h
- L4049 tt_metal/include/compute_kernel_api/eltwise_unary/i1.h
- L4092 tt_metal/include/compute_kernel_api/eltwise_unary/identity.h
- L4147 tt_metal/include/compute_kernel_api/eltwise_unary/isinf_isnan.h
- L4273 tt_metal/include/compute_kernel_api/eltwise_unary/left_shift.h
- L4320 tt_metal/include/compute_kernel_api/eltwise_unary/log1p.h
- L4370 tt_metal/include/compute_kernel_api/eltwise_unary/logical_not_noti.h
- L4427 tt_metal/include/compute_kernel_api/eltwise_unary/negative.h
- L4471 tt_metal/include/compute_kernel_api/eltwise_unary/prelu.h
- L4516 tt_metal/include/compute_kernel_api/eltwise_unary/rand.h
- L4563 tt_metal/include/compute_kernel_api/eltwise_unary/recip.h
- L4615 tt_metal/include/compute_kernel_api/eltwise_unary/relu.h
- L4741 tt_metal/include/compute_kernel_api/eltwise_unary/remainder.h
- L4791 tt_metal/include/compute_kernel_api/eltwise_unary/reverseops.h
- L4844 tt_metal/include/compute_kernel_api/eltwise_unary/right_shift.h
- L4891 tt_metal/include/compute_kernel_api/eltwise_unary/rounding.h
- L5066 tt_metal/include/compute_kernel_api/eltwise_unary/rsqrt.h
- L5116 tt_metal/include/compute_kernel_api/eltwise_unary/sfpu_int_sum.h
- L5153 tt_metal/include/compute_kernel_api/eltwise_unary/sfpu_split_includes.h
- L5323 tt_metal/include/compute_kernel_api/eltwise_unary/softplus.h
- L5372 tt_metal/include/compute_kernel_api/eltwise_unary/sqrt.h
- L5422 tt_metal/include/compute_kernel_api/eltwise_unary/threshold.h
- L5469 tt_metal/include/compute_kernel_api/eltwise_unary/trigonometry.h
- L5681 tt_metal/include/compute_kernel_api/eltwise_unary/typecast.h
- L5750 tt_metal/include/compute_kernel_api/eltwise_unary/where.h
- L5806 tt_metal/include/compute_kernel_api/gcd.h
- L5856 tt_metal/include/compute_kernel_api/layernorm.h
- L5869 tt_metal/include/compute_kernel_api/lcm.h
- L5919 tt_metal/include/compute_kernel_api/mask.h
- L5978 tt_metal/include/compute_kernel_api/matmul.h
- L6280 tt_metal/include/compute_kernel_api/mul_int32_sfpu.h
- L6331 tt_metal/include/compute_kernel_api/mul_int_sfpu.h
- L6382 tt_metal/include/compute_kernel_api/pack.h
- L6556 tt_metal/include/compute_kernel_api/pack_untilize.h
- L6794 tt_metal/include/compute_kernel_api/quantization.h
- L6919 tt_metal/include/compute_kernel_api/reconfig_data_format.h
- L6995 tt_metal/include/compute_kernel_api/reduce.h
- L7133 tt_metal/include/compute_kernel_api/reg_api.h
- L7220 tt_metal/include/compute_kernel_api/reshuffle.h
- L7268 tt_metal/include/compute_kernel_api/softmax.h
- L7281 tt_metal/include/compute_kernel_api/sub_int_sfpu.h
- L7347 tt_metal/include/compute_kernel_api/tile_move_copy.h
- L7448 tt_metal/include/compute_kernel_api/tilize.h
- L7933 tt_metal/include/compute_kernel_api/transpose_wh.h
- L8050 tt_metal/include/compute_kernel_api/transpose_wh_dest.h
- L8101 tt_metal/include/compute_kernel_api/untilize.h
- L8210 tt_metal/include/compute_kernel_api/welford.h
- L8310 tt_metal/include/compute_kernel_api/xlogy.h

## tt-metal-dataflow-api (2245 lines)
- L9 tt_metal/hw/inc/dataflow_api.h

## tt-metal-docs (4094 lines)
- L9 METALIUM_GUIDE.md
- L627 docs/source/tt-metalium/tt_metal/programming_model/index.rst
- L633 docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst
- L911 docs/source/tt-metalium/tt_metal/advanced_topics/index.rst
- L919 docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst
- L1193 docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst
- L1334 docs/source/tt-metalium/tt_metal/examples/dram_loopback.rst
- L1578 docs/source/tt-metalium/tt_metal/examples/eltwise_binary.rst
- L1866 docs/source/tt-metalium/tt_metal/examples/eltwise_sfpu.rst
- L2112 docs/source/tt-metalium/tt_metal/examples/index.rst
- L2116 docs/source/tt-metalium/tt_metal/examples/matmul_multi_core.rst
- L2545 docs/source/tt-metalium/tt_metal/examples/matmul_multi_core_optimizations/data_mcast.rst
- L2891 docs/source/tt-metalium/tt_metal/examples/matmul_multi_core_optimizations/data_reuse.rst
- L3114 docs/source/tt-metalium/tt_metal/examples/matmul_multi_core_optimized.rst
- L3126 docs/source/tt-metalium/tt_metal/examples/matmul_single_core.rst
- L3513 docs/source/tt-metalium/tt_metal/apis/kernel_apis/circular_buffers/circular_buffers.rst
- L3519 docs/source/tt-metalium/tt_metal/apis/kernel_apis/compute/compute.rst
- L3567 docs/source/tt-metalium/tt_metal/apis/kernel_apis/compute/init_functions.rst
- L3573 docs/source/tt-metalium/tt_metal/apis/kernel_apis/data_movement/data_movement.rst
- L3577 docs/source/tt-metalium/tt_metal/apis/kernel_apis/data_movement/ordering.rst
- L3595 docs/source/tt-metalium/tt_metal/apis/kernel_apis/kernel_args/kernel_args.rst
- L3599 docs/source/tt-metalium/tt_metal/apis/kernel_apis/pack_unpack/packing_apis.rst
- L3605 docs/source/tt-metalium/tt_metal/apis/kernel_apis/sfpu/llk.rst
