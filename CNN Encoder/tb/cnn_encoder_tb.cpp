#include <iostream>
#include <fstream>
#include "cnn_encoder.h"

int main() {
    fixed_t input[IMG_HEIGHT][IMG_WIDTH][CONV1_IN_CH];
    fixed_t output[IMG_HEIGHT / 2][IMG_WIDTH / 2][CONV2_OUT_CH];

    // === Read binary input from file ===
    std::ifstream fin("100.bin", std::ios::binary);
    if (!fin) {
        std::cerr << " Could not open input file.\n";
        return 1;
    }

    for (int i = 0; i < IMG_HEIGHT; ++i) {
        for (int j = 0; j < IMG_WIDTH; ++j) {
            float val;
            fin.read(reinterpret_cast<char*>(&val), sizeof(float));
            input[i][j][0] = fixed_t(val);
        }
    }
    fin.close();

    // === Run hardware encoder ===
    encoder_hw(input, output);

    // === Save output to binary file ===
    std::ofstream fout("compressed_output.bin", std::ios::binary);
    if (!fout) {
        std::cerr << " Could not open output file.\n";
        return 1;
    }

    for (int i = 0; i < IMG_HEIGHT / 2; ++i) {
        for (int j = 0; j < IMG_WIDTH / 2; ++j) {
            float val = float(output[i][j][0]);
            fout.write(reinterpret_cast<char*>(&val), sizeof(float));
        }
    }

    fout.close();
    std::cout << " Compressed output written to 'compressed_output.bin'\n";
    return 0;
}
