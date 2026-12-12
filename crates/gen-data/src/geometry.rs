//! Active right-handed rotations, column vectors, row-major storage. Metres and radians.
use super::*;
pub type Vec3 = [f64; 3];
pub type Mat3 = [Vec3; 3];
pub type Quaternion = [f64; 4]; // w,x,y,z
fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn unit<const N: usize>(a: [f64; N]) -> Result<[f64; N]> {
    let n = dot(a, a).sqrt();
    check(n > 1e-14 && n.is_finite())?;
    Ok(a.map(|x| x / n))
}
fn plus(a: Vec3, s: f64, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + s * b[i])
}
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn transpose(a: Mat3) -> Mat3 {
    std::array::from_fn(|i| a.map(|row| row[i]))
}
fn mv(a: Mat3, b: Vec3) -> Vec3 {
    a.map(|v| dot(v, b))
}
fn mm(a: Mat3, b: Mat3) -> Mat3 {
    let t = transpose(b);
    a.map(|row| t.map(|v| dot(row, v)))
}
fn valid(r: Mat3) -> Result<()> {
    for (i, row) in r.iter().enumerate() {
        check((dot(*row, *row) - 1.).abs() < 1e-6 && dot(*row, r[(i + 1) % 3]).abs() < 1e-6)?
    }
    check(dot(cross(r[0], r[1]), r[2]) > 0.)
}
pub fn so3_exp(w: Vec3) -> Mat3 {
    let u = dot(w, w);
    let t = u.sqrt();
    let (a, b) = if u < 1e-8 {
        (1. - u / 6., 0.5 - u / 24.)
    } else {
        (t.sin() / t, (1. - t.cos()) / u)
    };
    transpose(std::array::from_fn(|j| {
        let mut e = [0.; 3];
        e[j] = 1.;
        let v = cross(w, e);
        plus(plus(e, a, v), b, cross(w, v))
    }))
}
/// Principal rotation vector. At pi either sign represents the same rotation.
pub fn so3_log(r: Mat3) -> Result<Vec3> {
    valid(r)?;
    let v = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let s = dot(v, v).sqrt() * 0.5;
    let c = (r[0][0] + r[1][1] + r[2][2] - 1.) * 0.5;
    let t = s.atan2(c);
    if c < -0.999999 {
        let i = (0..3).max_by(|&i, &j| r[i][i].total_cmp(&r[j][j])).unwrap();
        let mut axis = std::array::from_fn(|j| (r[i][j] + r[j][i]) * 0.5);
        axis[i] -= c;
        let sign = if dot(axis, v) < 0. { -1. } else { 1. };
        return Ok(unit(axis)?.map(|x| x * sign * t));
    }
    let k = if s < 1e-10 { 0.5 } else { t / (2. * s) };
    Ok(v.map(|x| k * x))
}
pub fn quaternion_slerp(a: Quaternion, b: Quaternion, t: f64) -> Result<Quaternion> {
    check((0.0..=1.).contains(&t))?;
    let a = unit(a)?;
    let mut b = unit(b)?;
    let mut c = dot(a, b);
    if c < 0. {
        b = b.map(|v| -v);
        c = -c
    }
    let (u, v) = if c > 0.9995 {
        (1. - t, t)
    } else {
        let theta = c.acos();
        (
            ((1. - t) * theta).sin() / theta.sin(),
            (t * theta).sin() / theta.sin(),
        )
    };
    unit(std::array::from_fn(|i| u * a[i] + v * b[i]))
}
/// Input concatenates proposed first and second columns.
pub fn rotation_6d_to_matrix(x: [f64; 6]) -> Result<Mat3> {
    let a = unit([x[0], x[1], x[2]])?;
    let b = [x[3], x[4], x[5]];
    let z = unit(cross(a, b))?;
    Ok(transpose([a, cross(z, a), z]))
}
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub rotation: Mat3,
    pub translation_m: Vec3,
}
fn compose(a: Pose, b: Pose) -> Pose {
    Pose {
        rotation: mm(a.rotation, b.rotation),
        translation_m: plus(a.translation_m, 1., mv(a.rotation, b.translation_m)),
    }
}
fn inverse(a: Pose) -> Pose {
    let r = transpose(a.rotation);
    Pose {
        rotation: r,
        translation_m: mv(r, a.translation_m).map(|x| -x),
    }
}
/// Twist ordered `[rho_x,rho_y,rho_z,omega_x,omega_y,omega_z]`.
pub fn se3_exp(twist: [f64; 6]) -> Pose {
    let [x, y, z, i, j, k] = twist;
    let w = [i, j, k];
    let v = [x, y, z];
    let u = dot(w, w);
    let t = u.sqrt();
    let (a, b) = if u < 1e-8 {
        (0.5 - u / 24., 1. / 6. - u / 120.)
    } else {
        ((1. - t.cos()) / u, (t - t.sin()) / (t * u))
    };
    let q = cross(w, v);
    Pose {
        rotation: so3_exp(w),
        translation_m: plus(plus(v, a, q), b, cross(w, q)),
    }
}
pub fn se3_log(p: Pose) -> Result<[f64; 6]> {
    let w = so3_log(p.rotation)?;
    let u = dot(w, w);
    let t = u.sqrt();
    let k = if u < 1e-8 {
        1. / 12. + u / 720.
    } else {
        (1. - 0.5 * t / (0.5 * t).tan()) / u
    };
    let q = cross(w, p.translation_m);
    let [x, y, z] = plus(plus(p.translation_m, -0.5, q), k, cross(w, q));
    check([x, y, z].iter().all(|v| v.is_finite()))?;
    Ok([x, y, z, w[0], w[1], w[2]])
}
#[derive(Clone, Copy)]
pub enum Frame {
    Body,
    World,
}
pub fn absolute_to_delta(base: Pose, target: Pose, frame: Frame) -> Pose {
    match frame {
        Frame::Body => compose(inverse(base), target),
        Frame::World => compose(target, inverse(base)),
    }
}
pub fn delta_to_absolute(base: Pose, delta: Pose, frame: Frame) -> Pose {
    match frame {
        Frame::Body => compose(base, delta),
        Frame::World => compose(delta, base),
    }
}
#[derive(Clone, Copy)]
pub enum ActionSpace {
    Absolute,
    Delta(Frame),
}
pub fn convert_action_space(
    value: Pose,
    base: Pose,
    from: ActionSpace,
    to: ActionSpace,
) -> Result<Pose> {
    valid(value.rotation)?;
    valid(base.rotation)?;
    check(
        value
            .translation_m
            .iter()
            .chain(&base.translation_m)
            .all(|x| x.is_finite()),
    )?;
    let abs = match from {
        ActionSpace::Absolute => value,
        ActionSpace::Delta(f) => delta_to_absolute(base, value, f),
    };
    Ok(match to {
        ActionSpace::Absolute => abs,
        ActionSpace::Delta(f) => absolute_to_delta(base, abs, f),
    })
}
