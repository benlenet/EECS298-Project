#pragma once
#include <ap_fixed.h>
#define N 64
typedef ap_fixed<16, 6, AP_RND_CONV, AP_SAT> data_t;
typedef ap_fixed<40, 16> acc_t;
void smoke_top(const data_t a[N], const data_t b[N], data_t *out);
