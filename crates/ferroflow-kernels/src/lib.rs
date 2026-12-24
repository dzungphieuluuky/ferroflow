//! Portable CPU operations. Keep the original eight-lane reduction order.
#![forbid(unsafe_code)]
pub mod codec;
pub mod model;

#[inline(always)]
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        s[0] += x[0] * y[0];
        s[1] += x[1] * y[1];
        s[2] += x[2] * y[2];
        s[3] += x[3] * y[3];
        s[4] += x[4] * y[4];
        s[5] += x[5] * y[5];
        s[6] += x[6] * y[6];
        s[7] += x[7] * y[7];
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += x * y;
    }
    sum
}

/// Batched row-major X Wᵀ + b with optional SiLU. W has one row per bias.
/// Panics if shapes disagree or either layer dimension is zero.
pub fn linear_into(input: &[f32], weights: &[f32], bias: &[f32], output: &mut [f32], silu: bool) {
    let width = weights.len().checked_div(bias.len()).expect("empty bias");
    assert!(width > 0 && weights.len() == width * bias.len());
    assert_eq!(input.len() % width, 0);
    assert_eq!(
        (input.len() / width).checked_mul(bias.len()),
        Some(output.len())
    );
    for (x, y) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(bias.len()))
    {
        for ((o, w), b) in y.iter_mut().zip(weights.chunks_exact(width)).zip(bias) {
            let z = b + dot8(x, w);
            *o = if silu { z / (1.0 + (-z).exp()) } else { z };
        }
    }
}

#[test]
fn rows_and_remainders() {
    for width in 1..=33 {
        let x: Vec<_> = (0..2 * width).map(|i| i as f32).collect();
        let mut w = vec![1.; 2 * width];
        w[width..].fill(-1.);
        let mut y = [0.; 4];
        linear_into(&x, &w, &[1., 2.], &mut y, false);
        for (row, out) in x.chunks(width).zip(y.chunks(2)) {
            let sum = row.iter().sum::<f32>();
            assert_eq!(out, [1. + sum, 2. - sum]);
        }
    }
}

#[test]
fn silu_uses_signed_activation() {
    let mut out = [0.; 3];
    linear_into(&[-2., 0., 2.], &[1.], &[0.], &mut out, true);
    for (actual, expected) in out.into_iter().zip([-0.23840584, 0., 1.7615942]) {
        assert!((actual - expected).abs() < 2e-7);
    }
}
#[test]
fn fractional_lanes_and_tail_match_double_precision() {
    let x: [f32; 33] = std::array::from_fn(|i| (i as f32 - 13.) / 17.);
    let w: [f32; 33] = std::array::from_fn(|i| ((i * 7 % 11) as f32 - 4.) / 9.);
    let mut out = [0.];
    linear_into(&x, &w, &[0.125], &mut out, false);
    let expected = 0.125
        + x.iter()
            .zip(w)
            .map(|(&a, b)| f64::from(a) * f64::from(b))
            .sum::<f64>();
    assert!((f64::from(out[0]) - expected).abs() < 1e-6);
}
