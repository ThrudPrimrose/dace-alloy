// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// ttsim for tt-metal 0.63. Its UMD (tt-umd b4cf8ec) reaches the simulator only through libttsim_tile_{rd,wr}_bytes
// and libttsim_tensix_reset_{assert,deassert}. ttsim dropped the resets (v1.0.0) and made the tile calls
// UnsupportedFunctionality on Blackhole (v1.6.1: hosts must use the PCIe BAR, as on silicon). This library stands in
// for libttsim.so and does what newer tt-metal does: every tile access goes through a 2 MB TLB window of BAR0, and a
// reset is a write of the Tensix soft-reset register. The real library is $TTSIM_REAL.
// ttsim (v1.6.1+) boots a P150 with two Tensix columns harvested (clock off, out of multicast); UMD 0.63 never reads
// a simulator's harvesting and drives all 14 columns, so init turns those columns back on (unharvest).
//   gcc -O2 -shared -fPIC -Wl,-Bsymbolic -o libttsim.so ttsim063_shim.c -ldl  (-Bsymbolic: our own calls stay ours)
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Blackhole (tt-umd blackhole_implementation.hpp): soft-reset register and bits, 2 MB TLB windows in BAR0 with their
// 12-byte configuration registers at BAR0 + 0x1FC00000.
#define SOFT_RESET_ADDR 0xFFB121B0ull
#define ALL_RISCS ((1u << 11) | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 18))
#define BRISC (1u << 11)
#define TLB_SIZE (2ull << 20)
#define TLB_CFG 0x1FC00000ull
#define TLB_INDEX 183ull  // MEM_SMALL_READ_WRITE_TLB, as tt-umd
#define TLB_X_END 43
#define TLB_Y_END 49
#define TLB_ORDERING 70
#define ORDERING_STRICT 1ull
// NOC registers (tt-metal blackhole noc_parameters.h): NIU_CFG_0 bit 12 = tile clock off, ROUTER_CFG_1 = the columns
// multicast skips (non-Tensix columns 0, 8, 9 stay).
#define NOC_REGS(noc) (0xFFB20000ull + 0x10000ull * (noc))
#define NIU_CFG_0 0x100
#define ROUTER_CFG_1 0x108
#define CLOCK_OFF (1u << 12)
#define NONTENSIX_COLS 0x301u

typedef void (*rd_t)(uint64_t, void*, uint32_t);
typedef void (*wr_t)(uint64_t, const void*, uint32_t);
static void* real;
static int traced;  // TTSIM_SHIM_TRACE=N prints the first N calls
static uint64_t bar0;
static uint64_t mapped = ~0ull;  // the (x, y, 2 MB page) the window points at
static int bar;  // TTSIM_SHIM_BAR=1: the BAR path (ttsim v1.6.1+); else the tile calls (up to v1.6.0)

#define TRACE(...)                                                                               \
    do {                                                                                         \
        if (getenv("TTSIM_SHIM_TRACE") && traced++ < atoi(getenv("TTSIM_SHIM_TRACE")))           \
            fprintf(stderr, "shim: " __VA_ARGS__);                                               \
    } while (0)

static void* sym(const char* name) {
    if (!real) {
        const char* path = getenv("TTSIM_REAL");
        real = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;  // local: its symbols must never shadow ours
        if (!real) {
            fprintf(stderr, "ttsim063_shim: cannot load TTSIM_REAL=%s: %s\n", path ? path : "(unset)", dlerror());
            abort();
        }
    }
    void* f = dlsym(real, name);
    if (!f) {
        fprintf(stderr, "ttsim063_shim: %s missing in %s\n", name, getenv("TTSIM_REAL"));
        abort();
    }
    return f;
}

static void mem_wr(uint64_t a, const void* p, uint32_t n) { ((wr_t)sym("libttsim_pci_mem_wr_bytes"))(a, p, n); }
static void mem_rd(uint64_t a, void* p, uint32_t n) { ((rd_t)sym("libttsim_pci_mem_rd_bytes"))(a, p, n); }

// BAR0 of chip 0 (bus 0, device 0), with memory decoding and bus mastering on (TTSIM_SHIM_PCI_CMD=1).
static void open_bar(void) {
    uint32_t (*rd32)(uint32_t, uint32_t) = (uint32_t(*)(uint32_t, uint32_t))sym("libttsim_pci_config_rd32");
    void (*wr32)(uint32_t, uint32_t, uint32_t) = (void (*)(uint32_t, uint32_t, uint32_t))sym("libttsim_pci_config_wr32");
    if (getenv("TTSIM_SHIM_PCI_CMD") && atoi(getenv("TTSIM_SHIM_PCI_CMD")))  // ttsim before v1.10 lacks the register
        wr32(0, 0x4, rd32(0, 0x4) | 0x6);
    uint32_t low = rd32(0, 0x10);
    bar0 = low & ~0xFull;
    if ((low & 0x6) == 0x4) bar0 |= (uint64_t)rd32(0, 0x14) << 32;  // a 64-bit BAR
    TRACE("bar0 %#llx\n", (unsigned long long)bar0);
}

// Point the window at (x, y, the 2 MB page of addr); the window's address of addr.
static uint64_t window(uint32_t x, uint32_t y, uint64_t addr) {
    uint64_t page = addr / TLB_SIZE, key = ((uint64_t)x << 56) | ((uint64_t)y << 48) | page;
    if (key != mapped) {
        uint64_t lower = page | ((uint64_t)x << TLB_X_END) | ((uint64_t)(y & 0x3F) << TLB_Y_END);
        uint64_t upper = ORDERING_STRICT << (TLB_ORDERING - 64);
        uint32_t words[3] = {(uint32_t)lower, (uint32_t)(lower >> 32), (uint32_t)upper};
        for (int k = 0; k < 3; k++) mem_wr(bar0 + TLB_CFG + TLB_INDEX * 12 + 4 * k, &words[k], 4);
        mapped = key;
    }
    return bar0 + TLB_INDEX * TLB_SIZE + addr % TLB_SIZE;
}

void libttsim_tile_rd_bytes(uint32_t x, uint32_t y, uint64_t a, void* p, uint32_t n);
void libttsim_tile_wr_bytes(uint32_t x, uint32_t y, uint64_t a, const void* p, uint32_t n);

static int tensix(uint32_t x, uint32_t y) { return y >= 2 && y <= 11 && x >= 1 && x <= 16 && (x <= 7 || x >= 10); }

// Every Tensix tile clocked and in every Tensix tile's multicast, on both NOCs. The PCIe tile's own mask stays
// (ttsim reads its registers as host DMA): host multicast writes would skip the two columns.
static void unharvest(void) {
    for (uint32_t y = 2; y <= 11; y++)
        for (uint32_t x = 1; x <= 16; x++) {
            if (!tensix(x, y)) continue;
            for (uint32_t noc = 0; noc < 2; noc++) {
                uint32_t niu, router;
                libttsim_tile_rd_bytes(x, y, NOC_REGS(noc) + NIU_CFG_0, &niu, 4);
                libttsim_tile_rd_bytes(x, y, NOC_REGS(noc) + ROUTER_CFG_1, &router, 4);
                if ((router & NONTENSIX_COLS) != NONTENSIX_COLS) {
                    fprintf(stderr, "ttsim063_shim: tile %u,%u ROUTER_CFG_1=%#x lacks the non-Tensix columns\n", x, y, router);
                    abort();
                }
                if (niu & CLOCK_OFF) TRACE("unharvest %u,%u\n", x, y);
                niu &= ~CLOCK_OFF, router = NONTENSIX_COLS;
                libttsim_tile_wr_bytes(x, y, NOC_REGS(noc) + NIU_CFG_0, &niu, 4);
                libttsim_tile_wr_bytes(x, y, NOC_REGS(noc) + ROUTER_CFG_1, &router, 4);
            }
        }
}

void libttsim_init(void) {
    TRACE("init\n");
    ((void (*)(void))sym("libttsim_init"))();
    bar = getenv("TTSIM_SHIM_BAR") && atoi(getenv("TTSIM_SHIM_BAR"));
    if (bar) open_bar(), unharvest();
}
void libttsim_exit(void) {
    TRACE("exit\n");
    ((void (*)(void))sym("libttsim_exit"))();
}
void libttsim_clock(uint32_t n) { ((void (*)(uint32_t))sym("libttsim_clock"))(n); }

void libttsim_tile_rd_bytes(uint32_t x, uint32_t y, uint64_t a, void* p, uint32_t n) {
    TRACE("rd %u,%u %#llx %u\n", x, y, (unsigned long long)a, n);
    if (!bar) {
        ((void (*)(uint32_t, uint32_t, uint64_t, void*, uint32_t))sym("libttsim_tile_rd_bytes"))(x, y, a, p, n);
        return;
    }
    while (n) {  // a 2 MB window at a time
        uint32_t part = (uint32_t)(TLB_SIZE - a % TLB_SIZE) < n ? (uint32_t)(TLB_SIZE - a % TLB_SIZE) : n;
        mem_rd(window(x, y, a), p, part);
        a += part, p = (char*)p + part, n -= part;
    }
}
void libttsim_tile_wr_bytes(uint32_t x, uint32_t y, uint64_t a, const void* p, uint32_t n) {
    TRACE("wr %u,%u %#llx %u\n", x, y, (unsigned long long)a, n);
    if (!bar) {
        ((void (*)(uint32_t, uint32_t, uint64_t, const void*, uint32_t))sym("libttsim_tile_wr_bytes"))(x, y, a, p, n);
        return;
    }
    while (n) {
        uint32_t part = (uint32_t)(TLB_SIZE - a % TLB_SIZE) < n ? (uint32_t)(TLB_SIZE - a % TLB_SIZE) : n;
        mem_wr(window(x, y, a), p, part);
        a += part, p = (const char*)p + part, n -= part;
    }
}

// UMD 0.63 resets "every core" through core (0, 0), which is no Tensix tile, so (0, 0) becomes the write on every
// Blackhole Tensix tile (x 1-7 and 10-16, y 2-11). TENSIX_ASSERT_SOFT_RESET holds every RISC;
// TENSIX_DEASSERT_SOFT_RESET releases BRISC only (its firmware releases the others).
static void reset(uint32_t x, uint32_t y, uint32_t v) {
    if (x || y) {
        libttsim_tile_wr_bytes(x, y, SOFT_RESET_ADDR, &v, 4);
        return;
    }
    for (uint32_t ty = 2; ty <= 11; ty++)
        for (uint32_t tx = 1; tx <= 16; tx++)
            if (tensix(tx, ty)) libttsim_tile_wr_bytes(tx, ty, SOFT_RESET_ADDR, &v, 4);
}
void libttsim_tensix_reset_assert(uint32_t x, uint32_t y) {
    TRACE("reset_assert %u,%u\n", x, y);
    reset(x, y, ALL_RISCS);
}
void libttsim_tensix_reset_deassert(uint32_t x, uint32_t y) {
    TRACE("reset_deassert %u,%u\n", x, y);
    reset(x, y, ALL_RISCS & ~BRISC);
}
