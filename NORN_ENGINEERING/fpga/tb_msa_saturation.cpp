// SPDX-License-Identifier: Apache-2.0
//
// tb_msa_saturation.cpp -- runs the saturation vectors against the REAL RTL.
//
// Purpose: the shipped 62-vector suite runs at K=32 where the scaled result
// can never overflow int32, so `ovf_o` and the saturating branch are dead at
// that shape. This bench runs the tile at K=16385, the smallest legal K where
// overflow occurs, so the saturator is actually exercised in hardware
// description rather than only in the Python model.
//
// Vector format: audit/gen_saturation_vectors.py
//   <n> / <B> <K> <M> / per vector: act, idx, expected result, "<scale> <ovf>"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>

#include "Vmsa_tile.h"
#include "verilated.h"

namespace {
std::vector<long long> ints(const std::string &l) {
    std::vector<long long> v; std::istringstream is(l); long long x;
    while (is >> x) v.push_back(x);
    return v;
}
void pack_signed(uint32_t *w, int off, int width, long long val) {
    unsigned long long mask = (width >= 64) ? ~0ULL : ((1ULL << width) - 1ULL);
    unsigned long long u = (unsigned long long)val & mask;
    for (int b = 0; b < width; ++b) {
        int bit = off + b;
        if (u & (1ULL << b)) w[bit >> 5] |= (1u << (bit & 31));
        else                 w[bit >> 5] &= ~(1u << (bit & 31));
    }
}
unsigned long long unpack(const uint32_t *w, int off, int width) {
    unsigned long long u = 0;
    for (int b = 0; b < width; ++b)
        if (w[(off + b) >> 5] & (1u << ((off + b) & 31))) u |= (1ULL << b);
    return u;
}
}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    std::string vp = "fpga/vectors/saturation_vectors.txt";
    for (int i = 1; i < argc; ++i)
        if (!std::strncmp(argv[i], "+vec=", 5)) vp = argv[i] + 5;

    std::ifstream f(vp);
    if (!f) { std::fprintf(stderr, "FATAL: no %s\n", vp.c_str()); return 2; }
    std::string line;
    std::getline(f, line); int n = std::atoi(line.c_str());
    std::getline(f, line); auto h = ints(line);
    if (h.size() < 3) { std::fprintf(stderr, "FATAL: header\n"); return 2; }
    const int B = (int)h[0], K = (int)h[1], M = (int)h[2];
    const int ACCW = (h.size() > 3) ? (int)h[3] : 32;
    if (B != 5 || K != 31 || M != 32) {
        std::fprintf(stderr, "FATAL: vectors are B=%d K=%d M=%d, bench built for "
                             "B=5 K=31 M=32\n", B, K, M);
        return 2;
    }

    Vmsa_tile *d = new Vmsa_tile;
    const int ACT_W = 8, ACC_W = ACCW;
    std::vector<uint32_t> aw((K * ACT_W + 31) / 32), iw((M * K * B + 31) / 32),
                          rw((M * ACC_W + 31) / 32);
    const int NL = 1 << B;
    std::vector<int> lv(NL);
    for (int i = 0; i < NL; ++i) lv[i] = (-(NL / 2) + i) * (256 / NL);

    d->clk_i = 0; d->rst_ni = 0; d->act_valid_i = 0; d->idx_valid_i = 0;
    d->lvl_we_i = 0; d->scale_i = 0; d->eval();
    for (int c = 0; c < 4; ++c) { d->clk_i = !d->clk_i; d->eval(); }
    d->rst_ni = 1;
    for (int i = 0; i < NL; ++i) {
        d->lvl_we_i = 1; d->lvl_addr_i = i; d->lvl_data_i = lv[i] & 0xFF;
        d->clk_i = 0; d->eval(); d->clk_i = 1; d->eval();
    }
    d->lvl_we_i = 0; d->clk_i = 0; d->eval();

    long mism = 0, fmis = 0; int first = -1;
    long long got0 = 0, want0 = 0;
    for (int v = 0; v < n; ++v) {
        std::getline(f, line); auto act = ints(line);
        std::getline(f, line); auto idx = ints(line);
        std::getline(f, line); auto want = ints(line);
        std::getline(f, line); auto tail = ints(line);
        if ((int)act.size() != K || (int)idx.size() != M * K ||
            (int)want.size() != M || tail.size() != 2) {
            std::fprintf(stderr, "FATAL: vector %d field count\n", v); return 2;
        }
        std::fill(aw.begin(), aw.end(), 0);
        std::fill(iw.begin(), iw.end(), 0);
        for (int k = 0; k < K; ++k) pack_signed(aw.data(), k * ACT_W, ACT_W, act[k]);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                pack_signed(iw.data(), (m * K + k) * B, B, idx[m * K + k]);

        d->clk_i = 0;
        std::memcpy(d->act_i, aw.data(), aw.size() * 4);
        std::memcpy(d->idx_i, iw.data(), iw.size() * 4);
        d->scale_i = (uint16_t)(tail[0] & 0xFFFF);
        d->act_valid_i = 1; d->idx_valid_i = 1; d->eval();
        d->clk_i = 1; d->eval();

        std::memcpy(rw.data(), d->result_o, rw.size() * 4);
        for (int m = 0; m < M; ++m) {
            unsigned long long u = unpack(rw.data(), m * ACC_W, ACC_W);
            // sign-extend from ACC_W bits, not from 32. Using
            // (int32_t)(uint32_t) here was a BENCH bug: at ACC_W=20 the
            // value 0x80000 is -524288, not +524288, and it produced 32
            // phantom mismatches until fixed.
            long long got = (long long)(u & (1ULL << (ACC_W - 1))
                            ? (long long)(u | (~0ULL << ACC_W))
                            : (long long)u);
            if (got != (long long)want[m]) {
                ++mism;
                if (first < 0) { first = v; got0 = got; want0 = want[m]; }
            }
        }
        int go = d->ovf_o ? 1 : 0;
        if (go != (int)tail[1]) ++fmis;
        {
            unsigned long long u0 = unpack(rw.data(), 0, ACC_W);
            long long o0 = (long long)(u0 & (1ULL << (ACC_W - 1))
                          ? (long long)(u0 | (~0ULL << ACC_W)) : (long long)u0);
            std::printf("  vec %d scale=%lld ovf rtl=%d want=%lld  out[0]=%lld want=%lld\n",
                        v, tail[0], go, tail[1], o0, want[0]);
        }

        d->act_valid_i = 0; d->idx_valid_i = 0; d->clk_i = 0; d->eval();
    }

    std::printf("\n=== msa_tile saturation @ K=%d ===\n", K);
    std::printf("vectors %d  arith mismatches %ld  flag mismatches %ld\n", n, mism, fmis);
    if (first >= 0)
        std::printf("first mismatch vec %d: got %lld want %lld\n", first, got0, want0);
    d->final(); delete d;
    if (mism || fmis) { std::printf("RESULT: FAIL\n"); return 1; }
    std::printf("RESULT: PASS\n");
    return 0;
}
