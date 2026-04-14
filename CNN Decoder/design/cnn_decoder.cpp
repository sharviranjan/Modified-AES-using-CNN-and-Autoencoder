#include "cnn_decoder.h"
#include "dec1_w_vitis.h"
#include "dec1_b_q.h"
#include "dec2_w_vitis.h"
#include "dec2_b_q.h"

fixed_t relu(fixed_t x) {
    return (x > 0) ? x : fixed_t(0);
}

// Conv2D Layer 1: 64x64x1 → 64x64x16
void conv2d_dec1(
    fixed_t input[64][64][1],
    fixed_t output[64][64][16]
) {
#pragma HLS INLINE off
    for (int i = 1; i < 63; ++i) {
        for (int j = 1; j < 63; ++j) {
#pragma HLS PIPELINE II=1
            for (int och = 0; och < 16; ++och) {
#pragma HLS UNROLL
                fixed_t acc = dec1_b_q[och];
                for (int ki = 0; ki < 3; ++ki) {
                    for (int kj = 0; kj < 3; ++kj) {
#pragma HLS UNROLL
                        acc += input[i + ki - 1][j + kj - 1][0] * dec1_w_vitis[ki][kj][0][och];
                    }
                }
                output[i][j][och] = relu(acc);
            }
        }
    }
}

// Upsampling: 64x64x16 → 128x128x16
void upsample(
    fixed_t input[64][64][16],
    fixed_t output[128][128][16]
) {
#pragma HLS INLINE off
    for (int i = 0; i < 64; ++i) {
        for (int j = 0; j < 64; ++j) {
#pragma HLS PIPELINE II=1
            for (int ch = 0; ch < 16; ++ch) {
#pragma HLS UNROLL
                fixed_t val = input[i][j][ch];
                output[2*i][2*j][ch] = val;
                output[2*i+1][2*j][ch] = val;
                output[2*i][2*j+1][ch] = val;
                output[2*i+1][2*j+1][ch] = val;
            }
        }
    }
}

// Conv2D Layer 2: 128x128x16 → 128x128x1
void conv2d_dec2(
    fixed_t input[128][128][16],
    fixed_t output[128][128][1]
) {
#pragma HLS INLINE off
    for (int i = 1; i < 127; ++i) {
        for (int j = 1; j < 127; ++j) {
#pragma HLS PIPELINE II=1
            fixed_t acc = dec2_b_q[0];
            for (int ch = 0; ch < 16; ++ch) {
#pragma HLS UNROLL
                for (int ki = 0; ki < 3; ++ki) {
                    for (int kj = 0; kj < 3; ++kj) {
#pragma HLS UNROLL
                        acc += input[i + ki - 1][j + kj - 1][ch] * dec2_w_vitis[ki][kj][ch][0];
                    }
                }
            }
            output[i][j][0] = acc;  // Last layer may use sigmoid or identity
        }
    }
}

// =======================
// Top-level function
// =======================
void decoder_hw(
    fixed_t input[64][64][1],
    fixed_t output[128][128][1]
) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem
#pragma HLS INTERFACE s_axilite port=return bundle=control

    fixed_t buf1[64][64][16];
#pragma HLS bind_storage variable=buf1 type=ram_2p impl=bram
    fixed_t buf2[128][128][16];
#pragma HLS bind_storage variable=buf2 type=ram_2p impl=bram

    conv2d_dec1(input, buf1);
    upsample(buf1, buf2);
    conv2d_dec2(buf2, output);
}
