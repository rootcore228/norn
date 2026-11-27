#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include "Vmsa_tile_grouped.h"
#include "verilated.h"

static int failures = 0;

static void expect(const char *what, long long got, long long want) {
    if (got != want) {
        std::printf("  FAIL %-42s got %lld want %lld\n", what, got, want);
        ++failures;
    } else {
        std::printf("  ok   %-42s = %lld\n", what, got);
    }
}

static void pack(uint32_t *w, int off, int width, long long v) {
    unsigned long long u = (unsigned long long)v & ((1ULL << width) - 1ULL);
    for (int b = 0; b < width; ++b) {
        int bit = off + b;
        if (u & (1ULL << b)) w[bit >> 5] |= (1u << (bit & 31));
        else                 w[bit >> 5] &= ~(1u << (bit & 31));
    }
}

static long long unpack(const uint32_t *w, int off, int width) {
    unsigned long long u = 0;
    for (int b = 0; b < width; ++b)
        if (w[(off + b) >> 5] & (1u << ((off + b) & 31))) u |= (1ULL << b);
    if (width < 64 && (u & (1ULL << (width - 1)))) u |= ~0ULL << width;
    return (long long)u;
}

// ---- B1: grouped tile, group saturates while the sum fits ---------------
// K=31, NG=2, ACC_W=20, scales [32767, 0].
// group0: 16 lanes * (-128 * -128) = 262144 -> scaled 2097088 -> saturates
// group1: scale 0 -> contributes 0
// sum = 524287, fits in int20 -> no sum overflow
// Correct: ovf_o = 1.  Buggy: ovf_o = 0.
static void test_B1() {
    const int B = 5, K = 31, M = 32, NG = 2, ACC_W = 20, ACT_W = 8;
    const int NL = 1 << B;
    Vmsa_tile_grouped *d = new Vmsa_tile_grouped;
    std::vector<uint32_t> aw((K * ACT_W + 31) / 32), iw((M * K * B + 31) / 32),
                          rw((M * ACC_W + 31) / 32);
    std::vector<int> lv(NL);
    for (int i = 0; i < NL; ++i) lv[i] = (-(NL / 2) + i) * (256 / NL);

    auto clk = [&]() { d->clk_i = 0; d->eval(); d->clk_i = 1; d->eval(); };
    d->clk_i = 0; d->rst_ni = 0; d->act_valid_i = 0; d->idx_valid_i = 0;
    d->lvl_we_i = 0; d->scale_i = 0; d->eval();
    for (int c = 0; c < 4; ++c) clk();
    d->rst_ni = 1;
    for (int i = 0; i < NL; ++i) {
        d->lvl_we_i = 1; d->lvl_addr_i = i; d->lvl_data_i = lv[i] & 0xFF; clk();
    }
    d->lvl_we_i = 0; d->clk_i = 0; d->eval();

    std::fill(aw.begin(), aw.end(), 0);
    std::fill(iw.begin(), iw.end(), 0);
    for (int k = 0; k < K; ++k) pack(aw.data(), k * ACT_W, ACT_W, -128);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) pack(iw.data(), (m * K + k) * B, B, 0);

    unsigned long long sp = (32767ULL) | (0ULL << 16);
    d->clk_i = 0;
    std::memcpy(d->act_i, aw.data(), aw.size() * 4);
    std::memcpy(d->idx_i, iw.data(), iw.size() * 4);
    d->scale_i = sp;
    d->act_valid_i = 1; d->idx_valid_i = 1; d->eval();
    clk();

    std::memcpy(rw.data(), d->result_o, rw.size() * 4);
    expect("B1 group saturates -> ovf_o", d->ovf_o ? 1 : 0, 1);
    expect("B1 saturated value saturates", unpack(rw.data(), 0, ACC_W), 524287);
    d->final(); delete d;
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    std::printf("=== B1: grouped overflow propagation ===\n");
    test_B1();
    std::printf("\nRESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
