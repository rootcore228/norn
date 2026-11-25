// SPDX-License-Identifier: Apache-2.0
//
// tb_grouped_overflow.cpp -- proves or disproves the grouped-tile overflow bug.
//
// Vector format: tests/gen_grouped_overflow.py
//   <n> / <B> <K> <M> <NG> <ACC_W> / per vector: act, idx, scales, want, ovf, note
//
// Expected BEFORE the fix: vectors where a GROUP saturates but the final sum
// does not will report ovf_o = 0 (bug).
// Expected AFTER the fix: ovf_o = 1.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include "Vmsa_tile_grouped.h"
#include "verilated.h"

static std::vector<long long> ints(const std::string &l) {
    std::vector<long long> v; std::istringstream is(l); long long x;
    while (is >> x) v.push_back(x);
    return v;
}
static void pack(uint32_t *w, int off, int width, long long val) {
    unsigned long long u = (unsigned long long)val & ((1ULL << width) - 1ULL);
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
    if (width < 64 && (u & (1ULL << (width - 1))))
        u |= ~0ULL << width;
    return (long long)u;
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    std::string vp = "tests/vectors/grouped_overflow.txt";
    for (int i = 1; i < argc; ++i)
        if (!std::strncmp(argv[i], "+vec=", 5)) vp = argv[i] + 5;

    std::ifstream f(vp);
    if (!f) { std::fprintf(stderr, "FATAL: %s\n", vp.c_str()); return 2; }
    std::string line;
    std::getline(f, line); int n = std::atoi(line.c_str());
    std::getline(f, line); auto h = ints(line);
    const int B = (int)h[0], K = (int)h[1], M = (int)h[2], NG = (int)h[3],
              ACCW = (int)h[4];

    Vmsa_tile_grouped *d = new Vmsa_tile_grouped;
    const int ACT_W = 8, ACC_W = ACCW;
    std::vector<uint32_t> aw((K * ACT_W + 31) / 32), iw((M * K * B + 31) / 32),
                          rw((M * ACC_W + 31) / 32);
    const int NL = 1 << B;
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

    int arith_mis = 0, flag_mis = 0, flag_mis_on_ovf = 0;
    for (int v = 0; v < n; ++v) {
        std::getline(f, line); auto act = ints(line);
        std::getline(f, line); auto idx = ints(line);
        std::getline(f, line); auto sc = ints(line);
        std::getline(f, line); auto want = ints(line);
        std::getline(f, line); auto ovf = ints(line);
        std::string note; std::getline(f, note);

        // Full reset before every vector. ovf_o is STICKY by contract, so
        // without this each vector inherits the previous one's flag and the
        // test cannot isolate a single case. Reset also clears the codebook
        // (measured property), so it must be reloaded -- that is the second
        // reason this block exists.
        d->act_valid_i = 0; d->idx_valid_i = 0; d->lvl_we_i = 0;
        d->rst_ni = 0; d->clk_i = 0; d->eval();
        for (int c = 0; c < 2; ++c) clk();
        d->rst_ni = 1; clk();
        for (int i = 0; i < NL; ++i) {
            d->lvl_we_i = 1; d->lvl_addr_i = i; d->lvl_data_i = lv[i] & 0xFF; clk();
        }
        d->lvl_we_i = 0; d->clk_i = 0; d->eval();

        std::fill(aw.begin(), aw.end(), 0);
        std::fill(iw.begin(), iw.end(), 0);
        for (int k = 0; k < K; ++k) pack(aw.data(), k * ACT_W, ACT_W, act[k]);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                pack(iw.data(), (m * K + k) * B, B, idx[m * K + k]);

        unsigned long long sp = 0;
        for (int g = 0; g < NG; ++g)
            sp |= ((unsigned long long)(sc[g] & 0xFFFF) << (g * 16));

        d->clk_i = 0;
        std::memcpy(d->act_i, aw.data(), aw.size() * 4);
        std::memcpy(d->idx_i, iw.data(), iw.size() * 4);
        d->scale_i = sp;
        d->act_valid_i = 1; d->idx_valid_i = 1; d->eval();
        d->clk_i = 1; d->eval();

        std::memcpy(rw.data(), d->result_o, rw.size() * 4);
        for (int m = 0; m < M; ++m)
            if (unpack(rw.data(), m * ACC_W, ACC_W) != (long long)want[m]) ++arith_mis;
        int go = d->ovf_o ? 1 : 0;
        bool bad = go != (int)ovf[0];
        if (bad) {
            ++flag_mis;
            if (ovf[0]) ++flag_mis_on_ovf;
        }
        std::printf("  v%d ovf rtl=%d want=%d %s  out[0]=%lld want=%lld | %s\n",
                    v, go, (int)ovf[0], bad ? "<-- WRONG" : "ok",
                    unpack(rw.data(), 0, ACC_W), (long long)want[0], note.c_str());

        d->act_valid_i = 0; d->idx_valid_i = 0; d->clk_i = 0; d->eval();
    }

    std::printf("\n=== grouped overflow @ B=%d K=%d M=%d NG=%d ACC_W=%d ===\n",
                B, K, M, NG, ACC_W);
    std::printf("arith mismatches %d   flag mismatches %d (of which on ovf=1: %d)\n",
                arith_mis, flag_mis, flag_mis_on_ovf);
    d->final(); delete d;
    if (arith_mis || flag_mis) { std::printf("RESULT: FAIL\n"); return 1; }
    std::printf("RESULT: PASS\n");
    return 0;
}
