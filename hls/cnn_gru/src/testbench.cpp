#include "kernel.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    std::ifstream vectors(argc > 1 ? argv[1] : "vectors.txt");
    int neurons = 0, frames = 0;
    if (!(vectors >> neurons >> frames) || neurons < 1 || neurons > MAX_NEURONS || frames < 1) {
        std::cerr << "Invalid vector header\n";
        return 1;
    }

    constexpr int RESET_FRAMES = 5;
    using Frame = std::array<std::int16_t, MAX_NEURONS>;
    Frame input{}, output{};
    std::array<Frame, RESET_FRAMES> first_inputs{}, first_outputs{};
    int mismatches = 0;
    for (int t = 0; t < frames; ++t) {
        for (int n = 0; n < neurons; ++n) {
            if (!(vectors >> input[n])) {
                std::cerr << "Missing input word at frame " << t << ", neuron " << n << '\n';
                return 1;
            }
        }
        recurrent_frame(input.data(), output.data(), neurons, t == 0);
        for (int n = 0; n < neurons; ++n) {
            std::int16_t expected;
            if (!(vectors >> expected)) {
                std::cerr << "Missing expected word at frame " << t << ", neuron " << n << '\n';
                return 1;
            }
            if (t < RESET_FRAMES) first_outputs[t][n] = expected;
            if (output[n] == expected) continue;
            if (mismatches < 8)
                std::cerr << "Frame " << t << ", neuron " << n << ": " << output[n] << " != " << expected << '\n';
            ++mismatches;
        }
        if (t < RESET_FRAMES) first_inputs[t] = input;
    }

    recurrent_frame(input.data(), output.data(), 0, true);
    int reset_mismatches = 0;
    const int replay_frames = std::min(frames, RESET_FRAMES);
    for (int t = 0; t < replay_frames; ++t) {
        recurrent_frame(first_inputs[t].data(), output.data(), neurons, false);
        for (int n = 0; n < neurons; ++n) {
            if (output[n] != first_outputs[t][n]) ++reset_mismatches;
        }
    }
    std::cout << "Compared " << frames * neurons << " output words: " << mismatches << " mismatches\n"
              << "After reset, compared " << replay_frames * neurons << " output words: "
              << reset_mismatches << " mismatches\n";
    return (mismatches || reset_mismatches) ? 1 : 0;
}
