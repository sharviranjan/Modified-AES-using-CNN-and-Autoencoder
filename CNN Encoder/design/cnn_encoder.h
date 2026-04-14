#ifndef CNN_ENCODER_H
#define CNN_ENCODER_H

#include <ap_fixed.h>

#define IMG_HEIGHT 128
#define IMG_WIDTH  128
#define CONV1_IN_CH 1
#define CONV1_OUT_CH 16
#define CONV2_OUT_CH 1

typedef ap_fixed<16, 8> fixed_t;

void encoder_hw(
    fixed_t input[IMG_HEIGHT][IMG_WIDTH][CONV1_IN_CH],
    fixed_t output[IMG_HEIGHT / 2][IMG_WIDTH / 2][CONV2_OUT_CH]
);

#endif
