#include "cnn_encoder.h"
#include "conv1_w_vitis.h"
#include "conv1_b_q.h"
#include "conv2_w_vitis.h"
#include "conv2_b_q.h"

fixed_t relu(fixed_t x) {
    return (x > 0) ? x : fixed_t(0);
}

// Conv2D Layer 1: 128x128x1 → 128x128x16
void conv2d_1(
    fixed_t input[IMG_HEIGHT][IMG_WIDTH][CONV1_IN_CH],
    fixed_t output[IMG_HEIGHT][IMG_WIDTH][CONV1_OUT_CH]
) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=conv1_w_vitis complete dim=4
#pragma HLS ARRAY_PARTITION variable=conv1_b_q complete dim=1

    for (int i = 1; i < IMG_HEIGHT - 1; ++i) {
        for (int j = 1; j < IMG_WIDTH - 1; ++j) {
#pragma HLS PIPELINE II=9
            for (int och = 0; och < CONV1_OUT_CH; ++och) {
#pragma HLS UNROLL
                fixed_t acc = conv1_b_q[och];
                for (int ki = 0; ki < 3; ++ki) {
                    for (int kj = 0; kj < 3; ++kj) {
                        for (int ch = 0; ch < CONV1_IN_CH; ++ch) {
#pragma HLS UNROLL
                            acc += input[i + ki - 1][j + kj - 1][ch] *
                                   conv1_w_vitis[ki][kj][ch][och];
                        }
                    }
                }
                output[i][j][och] = relu(acc);
            }
        }
    }
}

// MaxPooling Layer
void maxpool(
    fixed_t input[IMG_HEIGHT][IMG_WIDTH][CONV1_OUT_CH],
    fixed_t output[IMG_HEIGHT / 2][IMG_WIDTH / 2][CONV1_OUT_CH]
) {
#pragma HLS INLINE off

    for (int i = 0; i < IMG_HEIGHT; i += 2) {
        for (int j = 0; j < IMG_WIDTH; j += 2) {
#pragma HLS PIPELINE II=1
            for (int ch = 0; ch < CONV1_OUT_CH; ++ch) {
#pragma HLS UNROLL
                fixed_t maxval = input[i][j][ch];
                for (int m = 0; m < 2; ++m) {
                    for (int n = 0; n < 2; ++n) {
#pragma HLS UNROLL
                        fixed_t val = input[i + m][j + n][ch];
                        if (val > maxval) maxval = val;
                    }
                }
                output[i / 2][j / 2][ch] = maxval;
            }
        }
    }
}

// Conv2D Layer 2: 64x64x16 → 64x64x1
void conv2d_2(
    fixed_t input[IMG_HEIGHT / 2][IMG_WIDTH / 2][CONV1_OUT_CH],
    fixed_t output[IMG_HEIGHT / 2][IMG_WIDTH / 2][CONV2_OUT_CH]
) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=conv2_w_vitis complete dim=4
#pragma HLS ARRAY_PARTITION variable=conv2_b_q complete dim=1

    for (int i = 1; i < (IMG_HEIGHT / 2) - 1; ++i) {
        for (int j = 1; j < (IMG_WIDTH / 2) - 1; ++j) {
#pragma HLS PIPELINE II=1
            for (int och = 0; och < CONV2_OUT_CH; ++och) {
                fixed_t acc = conv2_b_q[och];
                for (int ki = 0; ki < 3; ++ki) {
                    for (int kj = 0; kj < 3; ++kj) {
                        for (int ch = 0; ch < CONV1_OUT_CH; ++ch) {
#pragma HLS UNROLL
                            acc += input[i + ki - 1][j + kj - 1][ch] *
                                   conv2_w_vitis[ki][kj][ch][och];
                        }
                    }
                }
                output[i][j][och] = relu(acc);
            }
        }
    }
}

// Top-level hardware function
void encoder_hw(
    fixed_t input[IMG_HEIGHT][IMG_WIDTH][CONV1_IN_CH],
    fixed_t output[IMG_HEIGHT / 2][IMG_WIDTH / 2][CONV2_OUT_CH]
) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem
#pragma HLS INTERFACE s_axilite port=return bundle=control

    fixed_t buf1[IMG_HEIGHT][IMG_WIDTH][CONV1_OUT_CH];
#pragma HLS bind_storage variable=buf1 type=ram_2p impl=bram

    fixed_t buf2[IMG_HEIGHT / 2][IMG_WIDTH / 2][CONV1_OUT_CH];
#pragma HLS bind_storage variable=buf2 type=ram_2p impl=bram

    conv2d_1(input, buf1);
    maxpool(buf1, buf2);
    conv2d_2(buf2, output);
}
