// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Alias matching the read-only filename run_agent.py exposes to agents ("graupel_ref.h").
#ifndef ALLOY_GRAUPEL_REF_H
#define ALLOY_GRAUPEL_REF_H
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(ALLOY_FN)
#define ALLOY_FN __host__ __device__ static inline
#endif
#include "graupel_cell.h"
#endif
