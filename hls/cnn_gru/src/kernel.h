#pragma once

#include <cstdint>

#define MAX_NEURONS 1024

// One input and one output word per neuron. Reset clears all recurrent states
// before processing the frame. A zero-length call can reset without processing.
extern "C" void recurrent_frame(const std::int16_t samples[MAX_NEURONS],
                                std::int16_t rates[MAX_NEURONS], unsigned neurons, bool reset);
