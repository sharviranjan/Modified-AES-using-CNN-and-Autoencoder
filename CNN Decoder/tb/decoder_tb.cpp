#include <fstream>
#include <iostream>
#include "cnn_decoder.h"  // Your decoder header

int main() {
    // Input and output buffers
    fixed_t input[64][64][1];     // Assuming compressed shape
    fixed_t output[128][128][1];  // Full reconstructed image

    // Load compressed input
    FILE* fin = fopen("compressed_output.bin", "rb");
    fread(input, sizeof(float), 64 * 64, fin);
    fclose(fin);

    // Run decoder
    decoder_hw(input, output);  // Make sure decoder_hw is your top-level function

    // Save output — write full 128×128 float32 values (64KB)
    FILE* fout = fopen("reconstructed_output_from_decoder.bin", "wb");
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            float val = (float)output[i][j][0];  // Cast from fixed_t if needed
            fwrite(&val, sizeof(float), 1, fout);
        }
    }
    fclose(fout);

    std::cout << "Decoder output written successfully.\n";
    return 0;
}
