// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Fast reference of e3_graupel: the scalar reference (../graupel.c) with every exp and pow batched on Spatz. Cluster c
// takes cells [256c, 256c + 256). Four rounds alternate: all three cores (the DMA core too, idle between
// the transfers) write the arguments of the next exps
// and logs into TCDM arrays (one array per term, cells contiguous), then Spatz (core 0) evaluates them in place with
// the reference's own algorithms (exp: Cody-Waite + Taylor to r^7; log: exponent + atanh series), and the cores read
// them back. pow(x, y) = exp(y log x), as in the reference. Spatz uses only same-width float and integer lane
// operations (no masks, no vfwcvt/vfncvt), at most five m2 groups live, so nothing spills to the stack.
#include <riscv_vector.h>
#define G_TMELT 273.15f
#define G_RV 461.51f
#define G_QMIN 1.0e-15f
#define G_AMS 0.069f
#define G_V0S 25.0f
#define G_TX 3339.5f
#define G_DT 30.0f
#define G_NC 1.0e8f
// TCDM arrays of `part` floats: the 9 inputs, then the terms, then the 36 rates
enum { P, RHO, T, QV, QC, QI, QR, QS, QG,
       E_QSI, E_QSW, E_ALF, E_Y, E_NI, E_STK, E_RG,                      // round 1: exp
       L_T, L_QSR, L_QGR, L_QRR, L_B1, L_TAU,                             // round 1: log
       E_N0S, L_MI,                                                       // round 2
       L_S,                                                               // round 3
       E_SLOPE, E_SL35, E_SL075, E_MI067, E_DEP, E_T094, E_TAU068,        // round 4: exp
       E_QGR0949, E_QRR0167, E_QRR0556, E_QRR175, E_QRR1625, E_QRR0875, E_QSR075, E_QSR08, E_QGR06,
       NI, MI, NS, RATES };
static inline float gmin(float a, float b) { return a < b ? a : b; }
static inline float gmax(float a, float b) { return a > b ? a : b; }
static inline float gpos(float x) { return x > 1.0e-37f ? x : 1.0e-37f; }  // a log argument whose result goes unused
static float scalar_expf(float x) {  // the reference's exp, for the one constant power
    const int k = (int)(x * 1.4426950f + (x >= 0.0f ? 0.5f : -0.5f));
    const float r = (x - (float)k * 0.69314575f) - (float)k * 1.4286068e-6f;
    const float e = 1.0f + r * (1.0f + r * (0.5f + r * (1.6666667e-1f + r * (4.1666667e-2f + r * (8.3333333e-3f
                    + r * (1.3888889e-3f + r * 1.9841270e-4f))))));
    union { float f; uint32_t u; } v = {e};
    v.u += (uint32_t)k << 23;
    return v.f;
}

static void vexp(float* x, uint32_t n) {  // x = exp(x) in place, x clamped to [-87, 88]
    for (uint32_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t a = __riscv_vfmax_vf_f32m2(__riscv_vfmin_vf_f32m2(__riscv_vle32_v_f32m2(x + i, vl), 88.0f, vl), -87.0f, vl);
        const vint32m2_t k = __riscv_vfcvt_x_f_v_i32m2(__riscv_vfmul_vf_f32m2(a, 1.4426950f, vl), vl);
        const vfloat32m2_t kf = __riscv_vfcvt_f_x_v_f32m2(k, vl);
        a = __riscv_vfnmsac_vf_f32m2(a, 0.69314575f, kf, vl);
        a = __riscv_vfnmsac_vf_f32m2(a, 1.4286068e-6f, kf, vl);  // r
        // Horner as multiply then add-scalar: no constant vectors to keep live
        vfloat32m2_t e = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(a, 1.9841270e-4f, vl), 1.3888889e-3f, vl);
        e = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(e, a, vl), 8.3333333e-3f, vl);
        e = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(e, a, vl), 4.1666667e-2f, vl);
        e = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(e, a, vl), 1.6666667e-1f, vl);
        e = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(e, a, vl), 0.5f, vl);
        e = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(e, a, vl), 1.0f, vl);
        e = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(e, a, vl), 1.0f, vl);
        const vint32m2_t bits = __riscv_vadd_vv_i32m2(__riscv_vreinterpret_v_f32m2_i32m2(e), __riscv_vsll_vx_i32m2(k, 23, vl), vl);
        __riscv_vse32_v_f32m2(x + i, __riscv_vreinterpret_v_i32m2_f32m2(bits), vl);
        i += vl;
    }
}

static void vlog(float* x, uint32_t n) {  // x = log(x) in place, x > 0: x = m 2^e, m in [1, 2), log m = 2 atanh(s)
    for (uint32_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m2(n - i);
        const vint32m2_t u = __riscv_vreinterpret_v_f32m2_i32m2(__riscv_vle32_v_f32m2(x + i, vl));
        const vfloat32m2_t e = __riscv_vfcvt_f_x_v_f32m2(__riscv_vsub_vx_i32m2(__riscv_vsra_vx_i32m2(u, 23, vl), 127, vl), vl);
        const vfloat32m2_t m = __riscv_vreinterpret_v_i32m2_f32m2(
            __riscv_vor_vx_i32m2(__riscv_vand_vx_i32m2(u, 0x7fffff, vl), 0x3f800000, vl));
        const vfloat32m2_t s = __riscv_vfdiv_vv_f32m2(__riscv_vfsub_vf_f32m2(m, 1.0f, vl), __riscv_vfadd_vf_f32m2(m, 1.0f, vl), vl);
        const vfloat32m2_t s2 = __riscv_vfmul_vv_f32m2(s, s, vl);
        // 1/13 first: s < 1/3, so the series ends at s^15/15
        vfloat32m2_t p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(s2, 7.6923077e-2f, vl), 9.0909091e-2f, vl);
        p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, s2, vl), 1.1111111e-1f, vl);
        p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, s2, vl), 1.4285714e-1f, vl);
        p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, s2, vl), 0.2f, vl);
        p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, s2, vl), 3.3333333e-1f, vl);
        p = __riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p, s2, vl), 1.0f, vl);
        p = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vf_f32m2(s, 2.0f, vl), p, vl);
        __riscv_vse32_v_f32m2(x + i, __riscv_vfmacc_vf_f32m2(p, 0.69314718f, e, vl), vl);
        i += vl;
    }
}

static void spatz(float* a, uint32_t part, uint32_t exp_first, uint32_t exp_last, uint32_t log_first, uint32_t log_last) {
    if (flex_get_core_id() == 0) {
        for (uint32_t k = exp_first; k < exp_last; ++k) vexp(a + k * part, part);
        for (uint32_t k = log_first; k < log_last; ++k) vlog(a + k * part, part);
        asm volatile("" ::: "memory");
    }
    flex_intra_cluster_sync();  // also orders Spatz's decoupled stores before the scalar cores read
}

static void round1(float* a, uint32_t part, uint32_t i) {
#define A(k) a[(k) * part + i]
    const float t = A(T), rho = A(RHO), tc = gmax(gmin(t, G_TMELT), G_TMELT - 40.0f) - G_TMELT;
    A(E_QSI) = 21.875f * (t - G_TMELT) / (t - 7.66f);
    A(E_QSW) = 17.269f * (t - G_TMELT) / (t - 35.86f);
    A(E_ALF) = 2.3025851f * (-1.65f + tc * (5.45e-2f + tc * 3.27e-4f));
    A(E_Y) = -0.107f * tc;
    A(E_NI) = 0.304f * (G_TMELT - t);
    A(E_STK) = 0.09f * (t - G_TMELT);
    A(E_RG) = 0.66f * (G_TMELT - 2.0f - t);
    A(L_T) = t;
    A(L_QSR) = gpos(A(QS) * rho);
    A(L_QGR) = gpos(A(QG) * rho);
    A(L_QRR) = gpos(A(QR) * rho);
    A(L_B1) = (A(QS) + 2.0e-6f) * rho / G_AMS;
    const float qc = A(QC), qr = A(QR);
    A(L_TAU) = qc > 1.0e-6f ? gmax(1.0e-30f, gmin(1.0f - qc / (qc + qr), 0.90f)) : 0.5f;
}

static void round2(float* a, uint32_t part, uint32_t i) {
    const float t = A(T), rho = A(RHO), tc = gmax(gmin(t, G_TMELT), G_TMELT - 40.0f) - G_TMELT;
    const float bet = 1.42f + tc * (1.19e-2f + tc * 9.6e-5f);
    A(E_N0S) = (4.0f - 3.0f * bet) * A(L_B1);
    const float ni = gmin(250.0e3f, 5.0f * A(E_NI)) / rho;
    A(NI) = ni;
    A(MI) = gmax(1.0e-12f, gmin(A(QI) / ni, 1.0e-9f));
    A(L_MI) = A(MI);
}

static void round3(float* a, uint32_t part, uint32_t i) {
    const float qs = A(QS), rho = A(RHO), alf = A(E_ALF);
    float ns = 8.0e5f, base = 1.0f;
    if (qs > G_QMIN) {
        const float n0s = 13.5f * A(E_N0S) / (alf * alf * alf), n0s1 = 13.5f * 5.65e5f, y = A(E_Y);
        ns = gmin(gmin(1.0e2f * n0s1 * y, 1.0e9f), gmax(gmax(0.5f * n0s1 * y, 1.0e6f), n0s));
        base = G_AMS * 2.0f * ns / (qs * rho);
    }
    A(NS) = ns;
    A(L_S) = base;
}

static void round4(float* a, uint32_t part, uint32_t i) {
    const float ls = A(L_S) * (1.0f / 3.0f), lmi = A(L_MI);
    A(E_SLOPE) = ls;
    A(E_SL35) = -3.5f * ls;
    A(E_SL075) = -0.75f * ls;
    A(E_MI067) = -0.67f * lmi;
    A(E_DEP) = (2.0f / 3.0f) * (-19.624654f - lmi);  // log(3e-9 / mi)
    A(E_T094) = 0.94f * A(L_T);
    A(E_TAU068) = 0.68f * A(L_TAU);
    A(E_QGR0949) = 0.94878f * A(L_QGR);
    A(E_QRR0167) = 0.16667f * A(L_QRR);
    A(E_QRR0556) = 0.55555f * A(L_QRR);
    A(E_QRR175) = 1.75f * A(L_QRR);
    A(E_QRR1625) = 1.625f * A(L_QRR);
    A(E_QRR0875) = 0.875f * A(L_QRR);
    A(E_QSR075) = 0.75f * A(L_QSR);
    A(E_QSR08) = 0.8f * A(L_QSR);
    A(E_QGR06) = 0.6f * A(L_QGR);
}

static void rates(float* a, uint32_t part, uint32_t i, float cx) {  // ../graupel.c's graupel_cell on the terms
    const float p = A(P), rho = A(RHO), t = A(T), qv = A(QV), qc = A(QC), qi = A(QI), qr = A(QR), qs = A(QS), qg = A(QG);
    const float dt = G_DT, tfrz_het1 = G_TMELT - 6.0f, tfrz_het2 = G_TMELT - 25.0f, tfrz_hom = G_TMELT - 37.0f;
    const int sig = gmax(gmax(qs, qi), qg) > G_QMIN, cold = t < G_TMELT, cold_sig = cold && sig;
    const float qvsi = 610.78f * A(E_QSI) / (rho * G_RV * t);
    const float dvsw = qv - 610.78f * A(E_QSW) / (rho * G_RV * t), dvsi = qv - qvsi;
    const float dvsw0 = qv - 610.78f / (rho * G_RV * G_TMELT);
    const float ns = A(NS), slope = qs > G_QMIN ? A(E_SLOPE) : 1.0e10f;
    const float slope_m35 = qs > G_QMIN ? A(E_SL35) : 0.0f;  // pow(slope, -3.5), used only when qs > QMIN
    const float ni = A(NI), mi = A(MI);
    const float stick = gmax(gmax(gmin(A(E_STK), 1.0f), 0.075f), 3.5e-3f * (t - (G_TMELT - 85.0f)));
    float eta = 0.0f;
    if (cold_sig) {
        const float aa = 2.8345e6f * 2.8345e6f / (2.40e-2f * G_RV), xx = cx / 287.04f * A(E_T094);
        eta = xx / (1.0f + aa * xx * qvsi / (t * t));
    }
    float vi = 0.0f;
    if (qi > G_QMIN) {
        vi = (4.0f * 0.19740230f * eta) * rho * qi * A(E_MI067) * dvsi;
        vi = vi > 0.0f ? gmin(vi, dvsi / dt) : gmax(gmax(vi, dvsi / dt), -qi / dt);
    }
    const float ice_dep = cold_sig ? gmin(gmax(vi, 0.0f), dvsi / dt) : 0.0f;
    float ci = (qc > G_QMIN && t < tfrz_hom) ? qc / dt : 0.0f;
    if (qi > G_QMIN && t > G_TMELT) ci = -qi / dt;
    float to_rain = 0.0f;
    if (qc > 1.0e-6f && t > tfrz_hom) {
        const float kernel = 9.44e9f / (20.0f * 2.60e-10f) * 4.0f * 6.0f / 9.0f;
        const float tt = gmax(1.0e-30f, gmin(1.0f - qc / (qc + qr), 0.90f));
        float phi = A(E_TAU068);
        const float omp = 1.0f - phi;
        phi = 6.00e2f * phi * omp * omp * omp;
        const float qq = qc * qc / G_NC, rt = tt / (tt + 5.0e-5f), rt2 = rt * rt;
        to_rain = kernel * qq * qq * (1.0f + phi / ((1.0f - tt) * (1.0f - tt))) + 5.25f * qc * qr * rt2 * rt2;
    }
    const int riming_c = t > tfrz_hom;
    const float to_snow = (gmin(qc, qs) > G_QMIN && riming_c) ? (2.61f * 0.9f * G_V0S * ns) * qc * slope_m35 : 0.0f;
    const float to_graupel = (gmin(qc, qg) > G_QMIN && riming_c) ? 4.43f * qc * A(E_QGR0949) : 0.0f;
    float rv = 0.0f;
    if (qr > G_QMIN && dvsw + qc <= 0.0f) {
        const float tw = t - G_TMELT;
        const float evap_max = (0.61f + tw * (-0.0163f + 1.111e-4f * tw)) * (-dvsw) / dt;
        rv = gmin(1.536e-3f * (1.0f + 19.0621f * A(E_QRR0167)) * (-dvsw) * A(E_QRR0556), evap_max);
    }
    float rg = 0.0f;
    const float tfrz_rain = G_TMELT - 2.0f;
    if (qr > G_QMIN && t < tfrz_rain) {
        if (t <= tfrz_hom) rg = qr / dt;
        else if (dvsw + qc <= 0.0f || qr > 0.1f * qc) rg = (A(E_RG) - 1.0f) * (9.95e-5f * A(E_QRR175));
    }
    if (gmin(qi, qr) > G_QMIN && qs > 1.0e-7f) rg += 1.24e-3f * (qi / mi) * A(E_QRR1625);
    float deposition = 0.0f;
    if (qi > G_QMIN) {
        const float b = 2.0f / 3.0f;
        deposition = gmax(0.0f, ice_dep) * (b / (A(E_DEP) - 1.0f))
                     + stick * (1.0e-3f * gmax(0.0f, qi) + qi * (2.61f * G_V0S * ns) * slope_m35);
    }
    const int nucleates = qi <= G_QMIN && ((t < tfrz_het2 && dvsi > 0.0f) || (t <= tfrz_het1 && qc > G_QMIN));
    const float nucleation = nucleates ? gmin(1.0e-12f * ni, gmax(0.0f, dvsi)) / dt : 0.0f;
    float ig = 0.0f;
    if (qi > G_QMIN && qg > G_QMIN) ig = stick * qi * 2.46f * A(E_QGR0949);
    if (qi > G_QMIN && qr > G_QMIN) ig += 1.72f * qi * A(E_QRR0875);
    const float sg = (gmin(qc, qs) > G_QMIN && riming_c) ? 0.5f * qc * A(E_QSR075) : 0.0f;
    const int melts = t > gmax(G_TMELT, G_TMELT - G_TX * dvsw0);
    const float sr = (melts && qs > G_QMIN) ? (79.6863f / p + 0.612654e-3f) * (t - G_TMELT + (G_TX - 389.5f) * dvsw0)
                                                  * A(E_QSR08) : 0.0f;
    const float gr = (melts && qg > G_QMIN) ? (12.31698f / p + 7.39441e-5f) * (t - G_TMELT + (G_TX - 389.5f) * dvsw0)
                                                  * A(E_QGR06) : 0.0f;
    const int warm_branch = t > G_TMELT - G_TX * dvsw0;
    float vs = 0.0f;
    if (qs > G_QMIN) {
        const float a1 = 0.4182f * 1195.2286f;
        float c = (4.0f * ns * eta / rho) * (1.0f + a1 * A(E_SL075)) * dvsi / (slope * slope + 1.0e-15f);
        if (c > 0.0f) c = gmin(c, dvsi / dt - ice_dep);
        if (qs <= 1.0e-7f) c = gmin(c, 0.0f);
        const float qsr = A(E_QSR08);
        const float w = warm_branch ? (31282.3f / p + 0.241897f) * gmin(0.0f, dvsw0) * qsr
                                    : (0.28003f - 0.146293e-6f * p) * dvsw * qsr;
        vs = gmax(cold ? c : w, -qs / dt);
    }
    float vg = 0.0f;
    if (qg > G_QMIN) {
        const float qgr = A(E_QGR06);
        const float w = warm_branch ? (0.153907f - 7.86703e-7f * p) * gmin(0.0f, dvsw0) * qgr
                                    : (0.0418521f - 4.7524e-8f * p) * dvsw * qgr;
        const float c = (0.398561f - 0.00152398f * t + 2554.99f / p + 2.6531e-7f * p) * dvsi * qgr;
        vg = gmax(cold ? c : w, -qg / dt);
    }
    enum { R = 0, I = 1, S = 2, G = 3, C = 4, V = 5 };
    float r[36];
    for (int k = 0; k < 36; ++k) r[k] = 0.0f;
    r[C * 6 + R] = cold ? to_rain : to_rain + to_snow + to_graupel;
    r[R * 6 + V] = rv;
    r[C * 6 + I] = gmax(ci, 0.0f);
    r[I * 6 + C] = -gmin(ci, 0.0f);
    r[C * 6 + S] = cold ? to_snow : 0.0f;
    r[C * 6 + G] = cold ? to_graupel : 0.0f;
    r[V * 6 + I] = (cold_sig ? gmax(vi, 0.0f) : 0.0f) + (cold ? nucleation : 0.0f);
    r[I * 6 + V] = cold_sig ? -gmin(vi, 0.0f) : 0.0f;
    r[I * 6 + S] = cold_sig ? deposition : 0.0f;
    r[I * 6 + G] = cold_sig ? ig : 0.0f;
    r[S * 6 + G] = cold_sig ? sg : 0.0f;
    r[R * 6 + G] = cold_sig ? rg : 0.0f;
    r[V * 6 + S] = sig ? gmax(vs, 0.0f) : 0.0f;
    r[S * 6 + V] = sig ? -gmin(vs, 0.0f) : 0.0f;
    r[V * 6 + G] = sig ? gmax(vg, 0.0f) : 0.0f;
    r[G * 6 + V] = sig ? -gmin(vg, 0.0f) : 0.0f;
    r[S * 6 + R] = sig ? sr : 0.0f;
    r[G * 6 + R] = sig ? gr : 0.0f;
    for (int k = 0; k < 36; ++k) A(RATES + k) = r[k] * 1.0e6f;  // mg/kg/s
#undef A
}

void alloy_kernel(uint64_t state, uint64_t in1, uint64_t in2, uint64_t out, uint32_t n) {
    (void)in1, (void)in2;
    const uint32_t part = n / 4, first = flex_get_cluster_id() * part, core = flex_get_core_id();
    float* a = (float*)local(0);
    if (flex_is_dm_core()) {
        for (uint32_t k = 0; k < 9; ++k) flex_dma_async_1d(local(4 * k * part), state + 4 * (k * n + first), 4 * part);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
    for (uint32_t i = core; i < part; i += ARCH_NUM_CORE_PER_CLUSTER) round1(a, part, i);
    flex_intra_cluster_sync();
    spatz(a, part, E_QSI, E_RG + 1, L_T, L_TAU + 1);
    for (uint32_t i = core; i < part; i += ARCH_NUM_CORE_PER_CLUSTER) round2(a, part, i);
    flex_intra_cluster_sync();
    spatz(a, part, E_N0S, E_N0S + 1, L_MI, L_MI + 1);
    for (uint32_t i = core; i < part; i += ARCH_NUM_CORE_PER_CLUSTER) round3(a, part, i);
    flex_intra_cluster_sync();
    spatz(a, part, 0, 0, L_S, L_S + 1);
    for (uint32_t i = core; i < part; i += ARCH_NUM_CORE_PER_CLUSTER) round4(a, part, i);
    flex_intra_cluster_sync();
    spatz(a, part, E_SLOPE, E_QGR06 + 1, 0, 0);
    const float cx = 2.22e-5f * scalar_expf(-1.94f * 5.6100211f) * 101325.0f;  // pow(TMELT, -1.94), log(273.15)
    for (uint32_t i = core; i < part; i += ARCH_NUM_CORE_PER_CLUSTER) rates(a, part, i, cx);
    flex_intra_cluster_sync();
    if (flex_is_dm_core()) {
        for (uint32_t k = 0; k < 36; ++k)
            flex_dma_async_1d(out + 4 * (k * n + first), (uint64_t)(uintptr_t)(a + (RATES + k) * part), 4 * part);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
}
