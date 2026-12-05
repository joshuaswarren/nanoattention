// vecLib vectorized scalar functions (Apple Accelerate) shimmed for Linux.
// Signature contract comes from Accelerate/vForce: vv<fn>f(y, x, n) applies
// fn element-wise over n floats.
#include <math.h>

void vvexpf(float *y, const float *x, const int *n) {
    for (int i = 0; i < *n; ++i) y[i] = expf(x[i]);
}
void vvtanhf(float *y, const float *x, const int *n) {
    for (int i = 0; i < *n; ++i) y[i] = tanhf(x[i]);
}
