// C-169 leg I (docs/C-169_PAS_8BITI_PLAN.md §3): the f32 division a / b, correctly rounded on our domain
// (b > 0 normal, |a / b| <= 127), as gpu_compute::q8_step::div_gpu models it: both operands brought to [1, 2) by exact
// powers of two (so the remainder is never subnormal under FTZ), r = rcp(b) refined once with an FMA, q0 = a * r, one
// remainder correction (Markstein), the exponent put back in two exact steps. `precise` keeps NAK from reassociating.
// Shared by q8_rows.comp and q8_cols_t.comp.
float q8_pow2(int k) { return uintBitsToFloat(uint(k + 127) << 23); }
int q8_exp(float v) { return int((floatBitsToUint(v) >> 23) & 0xffu) - 127; }

float q8_div(float a, float b) {
    if (a == 0.0) {
        return 0.0;
    }
    int ea = q8_exp(a);
    int eb = q8_exp(b);
    precise float an = a * q8_pow2(-ea);
    precise float bn = b * q8_pow2(-eb);
    precise float r0 = 1.0 / bn;
    precise float r = fma(fma(-bn, r0, 1.0), r0, r0);
    precise float q0 = an * r;
    precise float e = fma(-bn, q0, an);
    precise float q = fma(e, r, q0);
    int d = ea - eb;
    int h = d / 2;
    precise float y = (q * q8_pow2(h)) * q8_pow2(d - h);
    return y;
}

// round half to even, clamp to [-127, 127], as an int
int q8_round(float v) {
    return int(clamp(roundEven(v), -127.0, 127.0));
}

float q8_scale(float m) {
    float s = q8_div(m, 127.0);
    return s > 0.0 ? s : 1.0;
}
