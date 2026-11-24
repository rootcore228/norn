// SPDX-License-Identifier: Apache-2.0
//
// tb_msa_overflow_sticky.cpp -- verifies the STICKY overflow contract and its
// reset, at a shape where overflow is reachable (K=31, ACC_W=20).
//
// The shipped suite cannot test this: at K=32/ACC_W=32 overflow never occurs.
// Sequence:
//   1. drive an overflow vector      -> ovf_o must be 1
//   2. drive a NON-overflow vector   -> ovf_o must STAY 1 (sticky)
//   3. assert rst_ni for 2 cycles    -> ovf_o must clear to 0
//   4. drive a non-overflow vector   -> ovf_o must be 0 (cleared, not latched)
//
// A design without stickiness fails at step 2. A design whose flag is not
// resettable fails at step 3. Both are real defect classes.

#include <cstdio>
#include <cstring>
#include <vector>
#include "Vmsa_tile.h"
#include "verilated.h"

static const int B = 5, K = 31, M = 32, ACC_W = 20, ACT_W = 8;
static const int NL = 1 << B;

static void pack(uint32_t *w, int off, int width, long long v) {
    unsigned long long u = (unsigned long long)v & ((1ULL << width) - 1ULL);
    for (int b = 0; b < width; ++b) {
        int bit = off + b;
        if (u & (1ULL << b)) w[bit >> 5] |= (1u << (bit & 31));
        else                 w[bit >> 5] &= ~(1u << (bit & 31));
    }
}

int fails = 0;
static void expect(const char *what, int got, int want) {
    if (got != want) { std::printf("  FAIL %s: got %d want %d\n", what, got, want); ++fails; }
    else             { std::printf("  ok   %s = %d\n", what, got); }
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vmsa_tile *d = new Vmsa_tile;

    std::vector<uint32_t> aw((K * ACT_W + 31) / 32), iw((M * K * B + 31) / 32);
    std::vector<int> lv(NL);
    for (int i = 0; i < NL; ++i) lv[i] = (-(NL / 2) + i) * (256 / NL);

    auto clock = [&]() { d->clk_i = 0; d->eval(); d->clk_i = 1; d->eval(); };

    d->clk_i = 0; d->rst_ni = 0; d->act_valid_i = 0; d->idx_valid_i = 0;
    d->lvl_we_i = 0; d->scale_i = 0; d->eval();
    for (int c = 0; c < 4; ++c) clock();
    d->rst_ni = 1;
    for (int i = 0; i < NL; ++i) {
        d->lvl_we_i = 1; d->lvl_addr_i = i; d->lvl_data_i = lv[i] & 0xFF; clock();
    }
    d->lvl_we_i = 0; d->clk_i = 0; d->eval();

    auto drive = [&](int act_val, int idx_val, int scale_q12) {
        std::fill(aw.begin(), aw.end(), 0);
        std::fill(iw.begin(), iw.end(), 0);
        for (int k = 0; k < K; ++k) pack(aw.data(), k * ACT_W, ACT_W, act_val);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                pack(iw.data(), (m * K + k) * B, B, idx_val);
        d->clk_i = 0;
        std::memcpy(d->act_i, aw.data(), aw.size() * 4);
        std::memcpy(d->idx_i, iw.data(), iw.size() * 4);
        d->scale_i = (uint16_t)(scale_q12 & 0xFFFF);
        d->act_valid_i = 1; d->idx_valid_i = 1; d->eval();
        clock();
        d->act_valid_i = 0; d->idx_valid_i = 0; d->clk_i = 0; d->eval();
    };

    std::printf("=== sticky overflow contract (K=%d, ACC_W=%d) ===\n", K, ACC_W);

    // 1. overflow: |act|*|lvl|*K*scale/4096 exceeds 2**19-1
    drive(-128, 0, 32767);
    expect("after overflow vector, ovf", d->ovf_o, 1);

    // 2. non-overflow vector must NOT clear it
    drive(-4, 0, 4096);
    expect("after clean vector, ovf sticky", d->ovf_o, 1);

    // 3. reset must clear it
    d->rst_ni = 0;
    clock(); clock();
    expect("during reset, ovf", d->ovf_o, 0);
    d->rst_ni = 1; clock();
    expect("after reset released, ovf", d->ovf_o, 0);

    // 3b. reset ALSO clears the codebook (level registers are state), so
    //     reload it -- otherwise every product is 0 and overflow cannot occur.
    //     This is a real design characteristic worth documenting: a warm
    //     reset destroys the loaded codebook and it must be reloaded.
    for (int i = 0; i < NL; ++i) {
        d->lvl_we_i = 1; d->lvl_addr_i = i; d->lvl_data_i = lv[i] & 0xFF; clock();
    }
    d->lvl_we_i = 0; d->clk_i = 0; d->eval();

    // 4. a clean vector after reset leaves it 0
    drive(-4, 0, 4096);
    expect("clean vector after reset, ovf", d->ovf_o, 0);

    // 5. overflow again sets it again
    drive(-128, 0, 32767);
    expect("overflow after reset, ovf", d->ovf_o, 1);

    d->final(); delete d;
    std::printf("\nRESULT: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
