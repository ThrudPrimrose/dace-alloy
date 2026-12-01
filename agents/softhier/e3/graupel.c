// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Scalar reference of e3_graupel: HPCAgent-Bench's icon_graupel_rates (ICON AES graupel conversion rates, from
// mo_aes_graupel.f90) one cell at a time in f32. Cluster c takes cells [256c, 256c + 256) on its two compute cores.
// in0 holds the 9 state arrays p, rho, t, qv, qc, qi, qr, qs, qg of n cells each; out holds the 36 rates
// sx2x[a][b] (row 6a + b, n cells each) in mg/kg/s.
#define G_TMELT 273.15f
#define G_RV 461.51f
#define G_QMIN 1.0e-15f
#define G_AMS 0.069f
#define G_V0S 25.0f
#define G_TX 3339.5f
#define G_DT 30.0f
#define G_NC 1.0e8f
static inline float gmin(float a, float b) { return a < b ? a : b; }
static inline float gmax(float a, float b) { return a > b ? a : b; }
static inline float gqsat(float t, float rho, float a, float b) {
    return 610.78f * alloy_ref_expf(a * (t - G_TMELT) / (t - b)) / (rho * G_RV * t);
}
static void graupel_cell(const float* x, float* r) {  // x: p rho t qv qc qi qr qs qg; r: 36 rates (kg/kg/s)
    const float p = x[0], rho = x[1], t = x[2], qv = x[3], qc = x[4], qi = x[5], qr = x[6], qs = x[7], qg = x[8];
    const float dt = G_DT, tfrz_het1 = G_TMELT - 6.0f, tfrz_het2 = G_TMELT - 25.0f, tfrz_hom = G_TMELT - 37.0f;
    for (int k = 0; k < 36; ++k) r[k] = 0.0f;
    const int sig = gmax(gmax(qs, qi), qg) > G_QMIN, cold = t < G_TMELT, cold_sig = cold && sig;
    const float qvsi = gqsat(t, rho, 21.875f, 7.66f);
    const float dvsw = qv - gqsat(t, rho, 17.269f, 35.86f), dvsi = qv - qvsi;
    const float dvsw0 = qv - 610.78f / (rho * G_RV * G_TMELT);
    // snow number and slope
    const float tc = gmax(gmin(t, G_TMELT), G_TMELT - 40.0f) - G_TMELT;
    float ns = 8.0e5f, slope = 1.0e10f;
    if (qs > G_QMIN) {
        const float alf = alloy_ref_expf(2.3025851f * (-1.65f + tc * (5.45e-2f + tc * 3.27e-4f)));
        const float bet = 1.42f + tc * (1.19e-2f + tc * 9.6e-5f);
        const float n0s = 13.5f * alloy_ref_powf((qs + 2.0e-6f) * rho / G_AMS, 4.0f - 3.0f * bet) / (alf * alf * alf);
        const float y = alloy_ref_expf(-0.107f * tc), n0s1 = 13.5f * 5.65e5f;
        ns = gmin(gmin(1.0e2f * n0s1 * y, 1.0e9f), gmax(gmax(0.5f * n0s1 * y, 1.0e6f), n0s));
        slope = alloy_ref_powf(G_AMS * 2.0f * ns / (qs * rho), 1.0f / 3.0f);
    }
    // ice number, mass, sticking, deposition factor
    const float ni = gmin(250.0e3f, 5.0f * alloy_ref_expf(0.304f * (G_TMELT - t))) / rho;
    const float mi = gmax(1.0e-12f, gmin(qi / ni, 1.0e-9f));
    const float stick = gmax(gmax(gmin(alloy_ref_expf(0.09f * (t - G_TMELT)), 1.0f), 0.075f),
                             3.5e-3f * (t - (G_TMELT - 85.0f)));
    float eta = 0.0f;
    if (cold_sig) {
        const float a = 2.8345e6f * 2.8345e6f / (2.40e-2f * G_RV);
        const float cx = 2.22e-5f * alloy_ref_powf(G_TMELT, -1.94f) * 101325.0f;
        const float xx = cx / 287.04f * alloy_ref_powf(t, 0.94f);
        eta = xx / (1.0f + a * xx * qvsi / (t * t));
    }
    // vapour <-> ice
    float vi = 0.0f;
    if (qi > G_QMIN) {
        vi = (4.0f * 0.19740230f * eta) * rho * qi * alloy_ref_powf(mi, -0.67f) * dvsi;  // 4 * 130^(-1/3)
        vi = vi > 0.0f ? gmin(vi, dvsi / dt) : gmax(gmax(vi, dvsi / dt), -qi / dt);
    }
    const float ice_dep = cold_sig ? gmin(gmax(vi, 0.0f), dvsi / dt) : 0.0f;
    float ci = (qc > G_QMIN && t < tfrz_hom) ? qc / dt : 0.0f;
    if (qi > G_QMIN && t > G_TMELT) ci = -qi / dt;
    // cloud -> rain (autoconversion and accretion)
    float to_rain = 0.0f;
    if (qc > 1.0e-6f && t > tfrz_hom) {
        const float kernel = 9.44e9f / (20.0f * 2.60e-10f) * 4.0f * 6.0f / 9.0f;
        const float tau = gmax(1.0e-30f, gmin(1.0f - qc / (qc + qr), 0.90f));
        float phi = alloy_ref_powf(tau, 0.68f);
        const float omp = 1.0f - phi;
        phi = 6.00e2f * phi * omp * omp * omp;
        const float qq = qc * qc / G_NC, rt = tau / (tau + 5.0e-5f), rt2 = rt * rt;
        to_rain = kernel * qq * qq * (1.0f + phi / ((1.0f - tau) * (1.0f - tau))) + 5.25f * qc * qr * rt2 * rt2;
    }
    const int riming_c = t > tfrz_hom;
    const float to_snow = (gmin(qc, qs) > G_QMIN && riming_c)
                              ? (2.61f * 0.9f * G_V0S * ns) * qc * alloy_ref_powf(slope, -3.5f) : 0.0f;
    const float to_graupel = (gmin(qc, qg) > G_QMIN && riming_c) ? 4.43f * qc * alloy_ref_powf(qg * rho, 0.94878f) : 0.0f;
    // rain -> vapour
    float rv = 0.0f;
    if (qr > G_QMIN && dvsw + qc <= 0.0f) {
        const float tw = t - G_TMELT, qrr = qr * rho;
        const float evap_max = (0.61f + tw * (-0.0163f + 1.111e-4f * tw)) * (-dvsw) / dt;
        rv = gmin(1.536e-3f * (1.0f + 19.0621f * alloy_ref_powf(qrr, 0.16667f)) * (-dvsw) * alloy_ref_powf(qrr, 0.55555f),
                  evap_max);
    }
    // rain -> graupel (freezing, riming)
    float rg = 0.0f;
    const float tfrz_rain = G_TMELT - 2.0f;
    if (qr > G_QMIN && t < tfrz_rain) {
        if (t <= tfrz_hom) rg = qr / dt;
        else if (dvsw + qc <= 0.0f || qr > 0.1f * qc)
            rg = (alloy_ref_expf(0.66f * (tfrz_rain - t)) - 1.0f) * (9.95e-5f * alloy_ref_powf(qr * rho, 1.75f));
    }
    if (gmin(qi, qr) > G_QMIN && qs > 1.0e-7f) rg += 1.24e-3f * (qi / mi) * alloy_ref_powf(rho * qr, 1.625f);
    // ice -> snow (deposition autoconversion, aggregation), nucleation
    float deposition = 0.0f;
    if (qi > G_QMIN) {
        const float b = 2.0f / 3.0f;
        deposition = gmax(0.0f, ice_dep) * (b / (alloy_ref_powf(3.0e-9f / mi, b) - 1.0f))
                     + stick * (1.0e-3f * gmax(0.0f, qi) + qi * (2.61f * G_V0S * ns) * alloy_ref_powf(slope, -3.5f));
    }
    const int nucleates = qi <= G_QMIN && ((t < tfrz_het2 && dvsi > 0.0f) || (t <= tfrz_het1 && qc > G_QMIN));
    const float nucleation = nucleates ? gmin(1.0e-12f * ni, gmax(0.0f, dvsi)) / dt : 0.0f;
    // ice -> graupel, snow -> graupel
    float ig = 0.0f;
    if (qi > G_QMIN && qg > G_QMIN) ig = stick * qi * 2.46f * alloy_ref_powf(rho * qg, 0.94878f);
    if (qi > G_QMIN && qr > G_QMIN) ig += 1.72f * qi * alloy_ref_powf(rho * qr, 0.875f);
    const float sg = (gmin(qc, qs) > G_QMIN && riming_c) ? 0.5f * qc * alloy_ref_powf(qs * rho, 0.75f) : 0.0f;
    // melting
    const int melts = t > gmax(G_TMELT, G_TMELT - G_TX * dvsw0);
    const float sr = (melts && qs > G_QMIN) ? (79.6863f / p + 0.612654e-3f) * (t - G_TMELT + (G_TX - 389.5f) * dvsw0)
                                                  * alloy_ref_powf(qs * rho, 0.8f) : 0.0f;
    const float gr = (melts && qg > G_QMIN) ? (12.31698f / p + 7.39441e-5f) * (t - G_TMELT + (G_TX - 389.5f) * dvsw0)
                                                  * alloy_ref_powf(qg * rho, 0.6f) : 0.0f;
    // vapour <-> snow, vapour <-> graupel
    const int warm_branch = t > G_TMELT - G_TX * dvsw0;
    float vs = 0.0f;
    if (qs > G_QMIN) {
        const float a1 = 0.4182f * 1195.2286f;  // 0.4182 sqrt(V0S / 1.75e-5)
        float c = (4.0f * ns * eta / rho) * (1.0f + a1 * alloy_ref_powf(slope, -0.75f)) * dvsi / (slope * slope + 1.0e-15f);
        if (c > 0.0f) c = gmin(c, dvsi / dt - ice_dep);
        if (qs <= 1.0e-7f) c = gmin(c, 0.0f);
        const float qsr = alloy_ref_powf(qs * rho, 0.8f);
        const float w = warm_branch ? (31282.3f / p + 0.241897f) * gmin(0.0f, dvsw0) * qsr
                                    : (0.28003f - 0.146293e-6f * p) * dvsw * qsr;
        vs = gmax(cold ? c : w, -qs / dt);
    }
    float vg = 0.0f;
    if (qg > G_QMIN) {
        const float qgr = alloy_ref_powf(qg * rho, 0.6f);
        const float w = warm_branch ? (0.153907f - 7.86703e-7f * p) * gmin(0.0f, dvsw0) * qgr
                                    : (0.0418521f - 4.7524e-8f * p) * dvsw * qgr;
        const float c = (0.398561f - 0.00152398f * t + 2554.99f / p + 2.6531e-7f * p) * dvsi * qgr;
        vg = gmax(cold ? c : w, -qg / dt);
    }
    enum { R = 0, I = 1, S = 2, G = 3, C = 4, V = 5 };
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
    for (int k = 0; k < 36; ++k) r[k] *= 1.0e6f;  // mg/kg/s
}
void alloy_kernel(uint64_t state, uint64_t in1, uint64_t in2, uint64_t out, uint32_t n) {
    const uint32_t part = n / 4, first = flex_get_cluster_id() * part;
    float *in = (float*)local(0), *rates = in + 9 * part;
    if (flex_is_dm_core()) {
        for (uint32_t k = 0; k < 9; ++k) flex_dma_async_1d(local(4 * k * part), state + 4 * (k * n + first), 4 * part);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
    if (!flex_is_dm_core())
        for (uint32_t i = flex_get_core_id(); i < part; i += 2) {
            float x[9], r[36];
            for (uint32_t k = 0; k < 9; ++k) x[k] = in[k * part + i];
            graupel_cell(x, r);
            for (uint32_t k = 0; k < 36; ++k) rates[k * part + i] = r[k];
        }
    flex_intra_cluster_sync();
    if (flex_is_dm_core()) {
        for (uint32_t k = 0; k < 36; ++k)
            flex_dma_async_1d(out + 4 * (k * n + first), (uint64_t)(uintptr_t)(rates + k * part), 4 * part);
        flex_dma_async_wait_all();
    }
    flex_intra_cluster_sync();
}
