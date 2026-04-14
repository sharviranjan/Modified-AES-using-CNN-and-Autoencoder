#ifndef CNN_DECODER_H
#define CNN_DECODER_H

#include <ap_fixed.h>

#define IMG_WIDTH 128
#define IMG_HEIGHT 128

#define DEC1_IN_CH 1
#define DEC1_OUT_CH 16
#define DEC2_OUT_CH 1

typedef ap_fixed<16, 8> fixed_t;

void decoder_hw(
    fixed_t input[IMG_HEIGHT/2][IMG_WIDTH/2][DEC1_IN_CH],
    fixed_t output[IMG_HEIGHT][IMG_WIDTH][DEC2_OUT_CH]
);

#endif
