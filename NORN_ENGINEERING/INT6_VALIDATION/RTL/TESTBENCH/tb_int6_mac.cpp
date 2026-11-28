// SPDX-License-Identifier: Apache-2.0
//
// tb_int6_mac.cpp -- Verilator testbench comparing int6_mac_tile.sv against the
// Python golden model.
//
// Vector file format (written by gen_int6_vectors.py):
//   <n>
//   <M> <K> <ACT_W> <W_W> <ACC_W>
//   per vector, five lines:
//     K activations (signed decimal)
//     M*K weights   (signed decimal, row-major by output channel)
//     scale_q12 (signed decimal)
//     M expected results (signed decimal)
//     expected overflow flag (0/1)
//
// Exit code 0 = PASS, non-zero = FAIL. Never "prints results and exits 0".

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>

#include "Vint6_mac_tile.h"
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

long long unpack(const uint32_t *w, int off, int width) {
    unsigned long long u = 0;
    for (int b = 0; b < width; ++b)
        if (w[(off + b) >> 5] & (1u << ((off + b) & 31))) u |= (1ULL << b);
    if (width < 64 && (u & (1ULL << (width - 1)))) u |= ~0ULL << width;
    return (long long)u;
}

// Sign-extend a value already stored in a W-bit field of a long long.
long long sext(long long v, int width) {
    unsigned long long u = (unsigned long long)v & ((1ULL << width) - 1ULL);
    if (u & (1ULL << (width - 1))) u |= ~0ULL << width;
    return (long long)u;
}

}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    std::string vp = "RTL/TESTBENCH/vectors/int6_vectors.txt";
    for (int i = 1; i < argc; ++i)
        if (!std::strncmp(argv[i], "+vec=", 5)) vp = argv[i] + 5;

    std::ifstream f(vp);
    if (!f) { std::fprintf(stderr, "FATAL: cannot open %s\n", vp.c_str()); return 2; }
    std::string line;
    std::getline(f, line);
    const int nvec = std::atoi(line.c_str());
    std::getline(f, line);
    auto h = ints(line);
    if (h.size() != 5) { std::fprintf(stderr, "FATAL: header M K ACT_W W_W ACC_W\n"); return 2; }
    const int M = (int)h[0], K = (int)h[1], ACT_W = (int)h[2], W_W = (int)h[3],
              ACC_W = (int)h[4];

    if (M != 32 || K != 8 || ACT_W != 8 || W_W != 6) {
        std::fprintf(stderr,
            "FATAL: vectors are M=%d K=%d ACT_W=%d W_W=%d but this DUT is "
            "built for M=32 K=8 ACT_W=8 W_W=6\n",
            M, K, ACT_W, W_W);
        return 2;
    }

    Vint6_mac_tile *d = new Vint6_mac_tile;
    const int ADDR_W = 5;   // clog2(32*8) = 8 bits actually; use 8
    (void)ADDR_W;

    // act_i is exactly K*ACT_W = 64 bits here, which Verilator exposes as a
    // single 64-bit word (QData), not an array. result_o is M*ACC_W = 1024
    // bits, which IS an array of 32 words.
    // K and ACT_W are runtime values read from the header, so this is a
    // runtime check rather than static_assert.
    if (K * ACT_W != 64) { std::fprintf(stderr, "FATAL: bench assumes a "
        "64-bit activation port, got %d\n", K * ACT_W); return 2; }
    uint64_t act_word = 0;
    std::vector<uint32_t> rw((M * ACC_W + 31) / 32);

    auto clk = [&]() { d->clk_i = 0; d->eval(); d->clk_i = 1; d->eval(); };

    d->clk_i = 0; d->rst_ni = 0; d->act_valid_i = 0; d->w_we_i = 0;
    d->scale_i = 0; d->w_addr_i = 0; d->w_data_i = 0; d->eval();
    for (int c = 0; c < 4; ++c) clk();
    d->rst_ni = 1;

    long arith_mis = 0, flag_mis = 0, proto_err = 0;
    long first_v = -1; int first_m = -1;
    long long first_got = 0, first_want = 0;
    long total_checked = 0;

    for (int v = 0; v < nvec; ++v) {
        std::getline(f, line); auto act = ints(line);
        std::getline(f, line); auto wt = ints(line);
        std::getline(f, line); auto sc = ints(line);
        std::getline(f, line); auto want = ints(line);
        std::getline(f, line); auto ovf = ints(line);

        if ((int)act.size() != K || (int)wt.size() != M * K ||
            sc.size() != 1 || (int)want.size() != M || ovf.size() != 1) {
            std::fprintf(stderr, "FATAL: vector %d field count wrong\n", v);
            return 2;
        }

        // Full reset+reload per vector: ovf_o is sticky and the weight
        // registers are state, so without this each vector would inherit the
        // previous one's flag and weights.
        d->act_valid_i = 0; d->w_we_i = 0; d->rst_ni = 0; d->clk_i = 0; d->eval();
        for (int c = 0; c < 2; ++c) clk();
        d->rst_ni = 1; clk();

        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                d->w_we_i = 1;
                d->w_addr_i = m * K + k;
                d->w_data_i = (uint8_t)(wt[m * K + k] & 0x3F);
                clk();
            }
        }
        d->w_we_i = 0; d->clk_i = 0; d->eval();

        act_word = 0;
        for (int k = 0; k < K; ++k) {
            uint64_t lane = ((uint64_t)act[k]) & ((1ULL << ACT_W) - 1ULL);
            act_word |= lane << (k * ACT_W);
        }

        d->clk_i = 0;
        d->act_i = act_word;
        d->scale_i = (uint16_t)(sc[0] & 0xFFFF);
        d->act_valid_i = 1;
        d->eval();
        clk();
        d->act_valid_i = 0;
        d->eval();

        if (!d->result_valid_o) ++proto_err;

        std::memcpy(rw.data(), d->result_o, rw.size() * 4);
        for (int m = 0; m < M; ++m) {
            long long got = unpack(rw.data(), m * ACC_W, ACC_W);
            ++total_checked;
            if (got != (long long)want[m]) {
                ++arith_mis;
                if (first_v < 0) { first_v = v; first_m = m; first_got = got; first_want = want[m]; }
            }
        }
        if ((d->ovf_o ? 1 : 0) != (int)ovf[0]) ++flag_mis;
    }

    std::printf("\n=== int6_mac_tile vs Python golden ===\n");
    std::printf("vectors           : %d\n", nvec);
    std::printf("results compared  : %ld\n", total_checked);
    std::printf("arithmetic errors : %ld\n", arith_mis);
    std::printf("flag errors       : %ld\n", flag_mis);
    std::printf("protocol errors   : %ld\n", proto_err);
    if (first_v >= 0)
        std::printf("first mismatch    : vec %ld m %d got %lld want %lld\n",
                    first_v, first_m, first_got, first_want);

    d->final(); delete d;
    if (arith_mis || flag_mis || proto_err) { std::printf("\nRESULT: FAIL\n"); return 1; }
    std::printf("\nRESULT: PASS\n");
    return 0;
}
