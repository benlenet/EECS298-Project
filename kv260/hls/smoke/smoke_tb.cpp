#include "smoke.h"
#include <cstdio>

int main() {
  data_t a[N], b[N], out;
  acc_t ref = 0;
  for (int i = 0; i < N; ++i) {
    a[i] = 0.01 * i;
    b[i] = 0.5 - 0.005 * i;
    ref += a[i] * b[i];
  }
  smoke_top(a, b, &out);
  data_t r = ref;
  std::printf("out=%f ref=%f\n", out.to_double(), r.to_double());
  return out == r ? 0 : 1;
}
