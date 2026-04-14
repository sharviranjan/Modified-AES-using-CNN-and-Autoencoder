#ifndef DEC1_B_Q_H
#define DEC1_B_Q_H

#include <ap_fixed.h>
typedef ap_fixed<8,4> fixed_t;

// Shape: (16,), scaled by 2^4
const fixed_t dec1_b_q[16] = {
  0.250000,  0.000000,  0.187500,  0.062500,  0.125000,  0.000000,  -0.062500,  0.000000,
  0.000000,  0.000000,  0.000000,  0.187500,  0.187500,  0.125000,  0.000000,  0.000000

};

#endif // DEC1_B_Q_H
