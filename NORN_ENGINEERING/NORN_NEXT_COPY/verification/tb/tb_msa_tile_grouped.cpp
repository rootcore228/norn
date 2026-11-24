// SPDX-License-Identifier: Apache-2.0
//
// tb_msa_tile_grouped.cpp -- Verilator testbench for msa_tile_grouped.sv.
//
// Same contract as tb_msa_tile.cpp: an independent Python model produces the
// expected values, this bench applies them and fails on any mismatch.  The
// difference is that each vector carries NG scales, which is the feature under
// test -- a design that read only scale[0] would pass a single-scale vector set
// and fail this one.
//
// Vector format (verification/tb/gen_vectors_grouped.py):
//   <n>
//   <B> <K> <M> <NG>
//   per vector, five lines:
//     K act values
//     M*K indices (row-major by channel)
//     NG scales (Q4.12, signed)
//     M expected results
//     expected overflow flag

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>

#include "Vmsa_tile_grouped.h"
#include "verilated.h"

namespace {

std::vector<long long> read_ints(const std::string &line) {
    std::vector<long long> out;
    std::istringstream is(line);
    long long v;
    while (is >> v) out.push_back(v);
    return out;
}

void pack_signed(uint32_t *words, int bit_off, int w, long long val) {
    unsigned long long mask = (w >= 64) ? ~0ULL : ((1ULL << w) - 1ULL);
    unsigned long long u = (unsigned long long)val & mask;
    for (int b = 0; b < w; ++b) {
        int bit = bit_off + b;
        if (u & (1ULL << b)) words[bit >> 5] |= (1u << (bit & 31));
        else                 words[bit >> 5] &= ~(1u << (bit & 31));
    }
}

unsigned long long unpack_signed(const uint32_t *words, int bit_off, int w) {
    unsigned long long u = 0;
    for (int b = 0; b < w; ++b) {
        int bit = bit_off + b;
        if (words[bit >> 5] & (1u << (bit & 31))) u |= (1ULL << b);
    }
    return u;
}

}  // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    std::string vpath = "verification/tb/vectors/msa_tile_grouped_vectors.txt";
    for (int i = 1; i < argc; ++i)
        if (std::strncmp(argv[i], "+vec=", 5) == 0) vpath = argv[i] + 5;

    std::ifstream f(vpath);
    if (!f) { std::fprintf(stderr, "FATAL: cannot open %s\n", vpath.c_str()); return 2; }

    std::string line;
    std::getline(f, line);
    int nvec = std::atoi(line.c_str());
    std::getline(f, line);
    auto h = read_ints(line);
    if (h.size() != 4) { std::fprintf(stderr, "FATAL: header needs B K M NG\n"); return 2; }
    const int B = (int)h[0], K = (int)h[1], M = (int)h[2], NG = (int)h[3];

    if (B != 5 || K != 32 || M != 64 || NG != 4) {
        std::fprintf(stderr, "FATAL: vectors are B=%d K=%d M=%d NG=%d but this "
                             "DUT is built for B=5 K=32 M=64 NG=4\n", B, K, M, NG);
        return 2;
    }

    Vmsa_tile_grouped *dut = new Vmsa_tile_grouped;

    const int ACT_W = 8, LVL_W = 8, ACC_W = 32;
    std::vector<uint32_t> act_w((K * ACT_W + 31) / 32);
    std::vector<uint32_t> idx_w((M * K * B + 31) / 32);
    std::vector<uint32_t> res_w((M * ACC_W + 31) / 32);

    const int NL = 1 << B;
    std::vector<int> levels(NL);
    for (int i = 0; i < NL; ++i) levels[i] = (int)(-(NL / 2) + i) * (256 / NL);

    dut->clk_i = 0; dut->rst_ni = 0;
    dut->act_valid_i = 0; dut->idx_valid_i = 0;
    dut->lvl_we_i = 0; dut->scale_i = 0;
    dut->eval();
    for (int c = 0; c < 4; ++c) { dut->clk_i = !dut->clk_i; dut->eval(); }
    dut->rst_ni = 1;

    for (int i = 0; i < NL; ++i) {
        dut->lvl_we_i = 1; dut->lvl_addr_i = i;
        dut->lvl_data_i = levels[i] & 0xFF;
        dut->clk_i = 0; dut->eval();
        dut->clk_i = 1; dut->eval();
    }
    dut->lvl_we_i = 0;
    dut->clk_i = 0; dut->eval();

    long mismatches = 0, flag_mismatches = 0, protocol = 0, checked = 0;
    long first_bad_vec = -1; int first_bad_ch = -1;
    long long first_got = 0, first_want = 0;

    for (int v = 0; v < nvec; ++v) {
        std::getline(f, line); auto act = read_ints(line);
        std::getline(f, line); auto idx = read_ints(line);
        std::getline(f, line); auto scales = read_ints(line);
        std::getline(f, line); auto want = read_ints(line);
        std::getline(f, line); auto ovf = read_ints(line);

        if ((int)act.size() != K || (int)idx.size() != M * K ||
            (int)scales.size() != NG || (int)want.size() != M || ovf.size() != 1) {
            std::fprintf(stderr, "FATAL: vector %d field count wrong\n", v);
            return 2;
        }

        std::fill(act_w.begin(), act_w.end(), 0);
        std::fill(idx_w.begin(), idx_w.end(), 0);
        for (int k = 0; k < K; ++k) pack_signed(act_w.data(), k * ACT_W, ACT_W, act[k]);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k)
                pack_signed(idx_w.data(), (m * K + k) * B, B, idx[m * K + k]);

        // pack the NG scales
        unsigned long long scale_pack = 0;
        for (int g = 0; g < NG; ++g)
            scale_pack |= ((unsigned long long)(scales[g] & 0xFFFF) << (g * 16));

        dut->clk_i = 0;
        std::memcpy(dut->act_i, act_w.data(), act_w.size() * 4);
        std::memcpy(dut->idx_i, idx_w.data(), idx_w.size() * 4);
        // scale_i is a packed NG*16 port, exposed as a 64-bit word here
        dut->scale_i = scale_pack;
        dut->act_valid_i = 1; dut->idx_valid_i = 1;
        dut->eval();
        dut->clk_i = 1; dut->eval();

        std::memcpy(res_w.data(), dut->result_o, res_w.size() * 4);
        for (int m = 0; m < M; ++m) {
            unsigned long long raw = unpack_signed(res_w.data(), m * ACC_W, ACC_W);
            long long got = (long long)(int32_t)(uint32_t)raw;
            ++checked;
            if (got != (long long)want[m]) {
                ++mismatches;
                if (first_bad_vec < 0) {
                    first_bad_vec = v; first_bad_ch = m;
                    first_got = got; first_want = want[m];
                }
            }
        }
        int got_ovf = dut->ovf_o ? 1 : 0;
        if (got_ovf != (int)ovf[0]) ++flag_mismatches;
        if (!dut->result_valid_o) ++protocol;

        dut->act_valid_i = 0; dut->idx_valid_i = 0;
        dut->clk_i = 0; dut->eval();
    }

    std::printf("\n=== msa_tile_grouped vs reference model ===\n");
    std::printf("vectors          : %d\n", nvec);
    std::printf("channels checked : %ld\n", checked);
    std::printf("arith mismatches : %ld\n", mismatches);
    std::printf("flag mismatches  : %ld\n", flag_mismatches);
    std::printf("protocol errors  : %ld\n", protocol);
    if (first_bad_vec >= 0)
        std::printf("first mismatch   : vector %ld channel %d got %lld want %lld\n",
                    first_bad_vec, first_bad_ch, first_got, first_want);

    dut->final();
    delete dut;

    if (mismatches || flag_mismatches || protocol) {
        std::printf("\nRESULT: FAIL\n");
        return 1;
    }
    std::printf("\nRESULT: PASS\n");
    return 0;
}
