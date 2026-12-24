//! Checkpoint save/load for ActorCritic. Binary format v4 with optional normalization state, little-endian, std-only.
//! Saves weights, Adam moments, log_std with its moments, act_bound, and adam_t.
//! Env state and RNG state are not saved. Resume starts a fresh episode
//! with the loaded policy and optimizer state.

use crate::env::ObsNormalizer;
use crate::mlp::{ActorCritic, LayerNorm, Lin, Net};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

const MAGIC: &[u8] = b"FFCK";
const VERSION: u8 = 4;
const MAX_DIM: u32 = 100_000;
const MAX_LAYERS: u32 = 64;

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

struct Cur<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Cur<'_> {
    fn take(&mut self, n: usize) -> io::Result<&[u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| invalid("offset overflow"))?;
        if end > self.b.len() {
            return Err(invalid("unexpected end of checkpoint"));
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> io::Result<u32> {
        let r = self.take(4)?;
        Ok(u32::from_le_bytes([r[0], r[1], r[2], r[3]]))
    }
    fn f32(&mut self) -> io::Result<f32> {
        let r = self.take(4)?;
        Ok(f32::from_le_bytes([r[0], r[1], r[2], r[3]]))
    }
    fn vec_f32(&mut self, count: usize) -> io::Result<Vec<f32>> {
        let nbytes = count
            .checked_mul(4)
            .ok_or_else(|| invalid("vec size overflow"))?;
        let raw = self.take(nbytes)?;
        let mut out = Vec::with_capacity(count);
        for &c in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(c));
        }
        Ok(out)
    }
}
fn w_u32(w: &mut dyn Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn w_f32(w: &mut dyn Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn w_vec(w: &mut dyn Write, v: &[f32]) -> io::Result<()> {
    for x in v {
        w_f32(w, *x)?;
    }
    Ok(())
}

fn act_to_u8(act: crate::mlp::Activation) -> u8 {
    match act {
        crate::mlp::Activation::Tanh => 0,
        crate::mlp::Activation::ReLU => 1,
        crate::mlp::Activation::SiLU => 2,
        crate::mlp::Activation::ELU => 3,
    }
}

fn act_from_u8(v: u8) -> io::Result<crate::mlp::Activation> {
    match v {
        0 => Ok(crate::mlp::Activation::Tanh),
        1 => Ok(crate::mlp::Activation::ReLU),
        2 => Ok(crate::mlp::Activation::SiLU),
        3 => Ok(crate::mlp::Activation::ELU),
        _ => Err(invalid("unknown activation id")),
    }
}

fn save_net(w: &mut dyn Write, net: &Net) -> io::Result<()> {
    w.write_all(&[act_to_u8(net.act)])?;
    w_u32(w, net.layers.len() as u32)?;
    for l in net.layers.iter() {
        w_u32(w, l.in_dim as u32)?;
        w_u32(w, l.out_dim as u32)?;
        w_vec(w, &l.w)?;
        w_vec(w, &l.b)?;
        w_vec(w, &l.mw)?;
        w_vec(w, &l.mb)?;
        w_vec(w, &l.vw)?;
        w_vec(w, &l.vb)?;
    }
    w.write_all(&[u8::from(!net.layer_norms.is_empty())])?;
    for ln in &net.layer_norms {
        w_vec(w, &ln.g)?;
        w_vec(w, &ln.b)?;
        w_vec(w, &ln.mg)?;
        w_vec(w, &ln.mb)?;
        w_vec(w, &ln.vg)?;
        w_vec(w, &ln.vb)?;
    }
    Ok(())
}

fn load_net(c: &mut Cur, has_act: bool, has_ln: bool) -> io::Result<Net> {
    let act = if has_act {
        act_from_u8(c.u8()?)?
    } else {
        crate::mlp::Activation::Tanh
    };
    let n = c.u32()?;
    if n == 0 || n > MAX_LAYERS {
        return Err(invalid("bad layer count"));
    }
    let mut layers = Vec::new();
    for _ in 0..n {
        let in_dim = c.u32()?;
        let out_dim = c.u32()?;
        if in_dim == 0 || out_dim == 0 || in_dim > MAX_DIM || out_dim > MAX_DIM {
            return Err(invalid("bad layer dims"));
        }
        let nin = in_dim as usize;
        let nout = out_dim as usize;
        if layers.last().is_some_and(|prev: &Lin| prev.out_dim != nin) {
            return Err(invalid("disconnected layers"));
        }
        let nw = nin
            .checked_mul(nout)
            .ok_or_else(|| invalid("layer size overflow"))?;
        let w = c.vec_f32(nw)?;
        let b = c.vec_f32(nout)?;
        let mw = c.vec_f32(nw)?;
        let mb = c.vec_f32(nout)?;
        let vw = c.vec_f32(nw)?;
        let vb = c.vec_f32(nout)?;
        if vw.iter().chain(&vb).any(|&v| v < 0.) {
            return Err(invalid("negative Adam second moment"));
        }
        layers.push(Lin::from_state(nin, nout, w, b, mw, mb, vw, vb));
    }
    let mut layer_norms = Vec::new();
    if has_ln {
        let ln_flag = c.u8()?;
        if ln_flag > 1 {
            return Err(invalid("bad layernorm flag"));
        }
        if ln_flag == 1 && layers.len() > 1 {
            for l in &layers[..layers.len() - 1] {
                let d = l.out_dim;
                let g = c.vec_f32(d)?;
                let b = c.vec_f32(d)?;
                let mg = c.vec_f32(d)?;
                let mb = c.vec_f32(d)?;
                let vg = c.vec_f32(d)?;
                let vb = c.vec_f32(d)?;
                if vg.iter().chain(&vb).any(|&v| v < 0.) {
                    return Err(invalid("negative LayerNorm Adam second moment"));
                }
                layer_norms.push(LayerNorm::from_state(d, g, b, mg, mb, vg, vb));
            }
        }
    }
    Ok(Net {
        layers,
        act,
        layer_norms,
    })
}

fn write_atomic(
    path: &Path,
    write_fn: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    let mut tmp_name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("checkpoint"));
    tmp_name.push(format!(".tmp.{}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let result = (|| -> io::Result<()> {
        let f = File::create(&tmp)?;
        let mut w = BufWriter::new(f);
        write_fn(&mut w)?;
        w.flush()?;
        w.get_ref().sync_all()?;
        Ok(())
    })();
    if let Err(err) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

// Preserve Welford's unscaled second moment so continued updates are bit-exact.
fn check_norm(norm: &ObsNormalizer, dim: usize) -> io::Result<()> {
    if norm.mean.len() != dim
        || norm.m2.len() != dim
        || !norm.count.is_finite()
        || norm.count <= 0.
        || !norm.clip.is_finite()
        || norm.clip <= 0.
        || norm.mean.iter().any(|x| !x.is_finite())
        || norm.m2.iter().any(|x| !x.is_finite() || *x < 0.)
    {
        return Err(invalid("invalid observation normalizer"));
    }
    Ok(())
}
fn load_norm(c: &mut Cur, dim: usize) -> io::Result<ObsNormalizer> {
    let mut norm = ObsNormalizer::new(dim);
    norm.clip = c.f32()?;
    for x in std::iter::once(&mut norm.count)
        .chain(&mut norm.mean)
        .chain(&mut norm.m2)
    {
        *x = f64::from_le_bytes(c.take(8)?.try_into().unwrap());
    }
    check_norm(&norm, dim)?;
    Ok(norm)
}
fn write_raw(net: &ActorCritic, adam_t: f32, path: &Path) -> io::Result<()> {
    write_atomic(path, |w| {
        w.write_all(MAGIC)?;
        w.write_all(&[VERSION])?;
        w_f32(w, adam_t)?;
        w_u32(w, net.act_bound.len() as u32)?;
        w_vec(w, &net.act_bound)?;
        w_vec(w, &net.log_std)?;
        w_vec(w, &net.m_log_std)?;
        w_vec(w, &net.v_log_std)?;
        save_net(w, &net.actor)?;
        save_net(w, &net.critic)?;
        if let Some(actor) = &net.obs_norm {
            w.write_all(b"NORM")?;
            w.write_all(&[u8::from(net.critic_obs_norm.is_some())])?;
            for norm in std::iter::once(actor).chain(&net.critic_obs_norm) {
                w_f32(w, norm.clip)?;
                for x in std::iter::once(&norm.count)
                    .chain(&norm.mean)
                    .chain(&norm.m2)
                {
                    w.write_all(&x.to_le_bytes())?;
                }
            }
        }
        Ok(())
    })
}

pub fn save(net: &ActorCritic, adam_t: f32, path: &Path) -> io::Result<()> {
    let has_neg_v = net
        .actor
        .layers
        .iter()
        .chain(&net.critic.layers)
        .any(|l| l.vw.iter().chain(&l.vb).any(|&v| v < 0.))
        || net
            .actor
            .layer_norms
            .iter()
            .chain(&net.critic.layer_norms)
            .any(|ln| ln.vg.iter().chain(&ln.vb).any(|&v| v < 0.));
    if !net.parameters_and_optimizer_are_finite()
        || has_neg_v
        || !adam_t.is_finite()
        || adam_t < 1.
        || adam_t.fract() != 0.
        || net.v_log_std.iter().any(|&v| v < 0.)
        || net.act_bound.iter().any(|&v| v <= 0.)
        || net.std_devs().iter().any(|&s| !s.powi(2).is_normal())
    {
        return Err(invalid("invalid policy or optimizer state"));
    }
    if net.obs_norm.is_some()
        && net.critic_obs_norm.is_none()
        && net.actor.layers[0].in_dim != net.critic.layers[0].in_dim
    {
        return Err(invalid("missing privileged critic normalizer"));
    }
    if let Some(actor) = &net.obs_norm {
        check_norm(actor, net.actor.layers[0].in_dim)?;
    }
    if let Some(critic) = &net.critic_obs_norm {
        if net.obs_norm.is_none() {
            return Err(invalid("missing actor normalizer"));
        }
        check_norm(critic, net.critic.layers[0].in_dim)?;
    }
    write_raw(net, adam_t, path)
}

pub fn load(path: &Path) -> io::Result<(ActorCritic, f32)> {
    let data = std::fs::read(path)?;
    let mut c = Cur { b: &data, pos: 0 };
    if c.take(4)? != MAGIC {
        return Err(invalid("bad checkpoint magic"));
    }
    let version = c.u8()?;
    let adam_t = c.f32()?;
    let (nb, act_bound, log_std, m_log_std, v_log_std) = match version {
        1 => {
            let ls = c.f32()?;
            let m = c.f32()?;
            let v = c.f32()?;
            let nb = c.u32()? as usize;
            if nb == 0 || nb > MAX_DIM as usize {
                return Err(invalid("bad act_bound len"));
            }
            let act_bound = c.vec_f32(nb)?;
            (nb, act_bound, vec![ls; nb], vec![m; nb], vec![v; nb])
        }
        2 | 3 | VERSION => {
            let nb = c.u32()? as usize;
            if nb == 0 || nb > MAX_DIM as usize {
                return Err(invalid("bad act_bound len"));
            }
            let act_bound = c.vec_f32(nb)?;
            let log_std = c.vec_f32(nb)?;
            let m_log_std = c.vec_f32(nb)?;
            let v_log_std = c.vec_f32(nb)?;
            (nb, act_bound, log_std, m_log_std, v_log_std)
        }
        _ => return Err(invalid("unsupported checkpoint version")),
    };
    let has_act = version >= 3;
    let has_ln = version >= 4;
    let actor = load_net(&mut c, has_act, has_ln)?;
    let critic = load_net(&mut c, has_act, has_ln)?;

    if actor.layers.last().unwrap().out_dim != nb || critic.layers.last().unwrap().out_dim != 1 {
        return Err(invalid("inconsistent actor or critic dimensions"));
    }
    let mut net = ActorCritic::from_parts(actor, critic, log_std, act_bound, m_log_std, v_log_std);
    if version == VERSION && c.pos != data.len() {
        if c.take(4)? != b"NORM" {
            return Err(invalid("invalid checkpoint extension"));
        }
        let critic = c.u8()?;
        if critic > 1 || (critic == 0 && net.actor.layers[0].in_dim != net.critic.layers[0].in_dim)
        {
            return Err(invalid("invalid critic normalizer flag"));
        }
        net.obs_norm = Some(load_norm(&mut c, net.actor.layers[0].in_dim)?);
        if critic == 1 {
            net.critic_obs_norm = Some(load_norm(&mut c, net.critic.layers[0].in_dim)?);
        }
    }
    if c.pos != data.len() {
        return Err(invalid("trailing bytes in checkpoint"));
    }
    if !net.parameters_and_optimizer_are_finite()
        || !adam_t.is_finite()
        || adam_t < 1.
        || adam_t.fract() != 0.
        || net.v_log_std.iter().any(|&v| v < 0.)
        || net.act_bound.iter().any(|&v| v <= 0.)
        || net.std_devs().iter().any(|&s| !s.powi(2).is_normal())
    {
        return Err(invalid("invalid policy or optimizer state"));
    }
    Ok((net, adam_t))
}
// Fixed-architecture flow weights for fine-tuning. No Adam history or replay.
impl crate::fpo::VelocityNet {
    pub fn save_flow(&self, path: &Path, noise_scale: f32) -> io::Result<()> {
        if !matches!(noise_scale, 0.0 | 1.0)
            || self
                .net
                .layers
                .iter()
                .any(|l| l.w.iter().chain(&l.b).any(|x| !x.is_finite()))
        {
            return Err(invalid("invalid flow weights or decoder"));
        }
        write_atomic(path, |w| {
            w.write_all(b"FFVW\x02")?;
            w_f32(w, noise_scale)?;
            for dim in [self.obs_dim, self.act_dim, self.net.layers[0].out_dim] {
                w_u32(w, dim as u32)?;
            }
            for l in &self.net.layers {
                for x in l.w.iter().chain(&l.b) {
                    w_f32(w, *x)?;
                }
            }
            Ok(())
        })
    }

    pub fn load_flow(path: &Path, od: usize, ad: usize) -> io::Result<(Self, f32)> {
        let bytes = std::fs::read(path)?;
        let mut c = Cur { b: &bytes, pos: 0 };
        let scale = match c.take(5)? {
            b"FFVW\x01" => 1.,
            b"FFVW\x02" => c.f32()?,
            _ => return Err(invalid("not a flow checkpoint")),
        };
        if !matches!(scale, 0.0 | 1.0) || c.u32()? as usize != od || c.u32()? as usize != ad {
            return Err(invalid("flow format or environment dimensions mismatch"));
        }
        let hidden = c.u32()? as usize;
        if !(1..=2048).contains(&hidden) {
            return Err(invalid("invalid flow width"));
        }
        let mut flow = Self::new(&mut crate::env::Rng::new(1), od, ad, hidden);
        for l in &mut flow.net.layers {
            for x in l.w.iter_mut().chain(&mut l.b) {
                *x = c.f32()?;
                if !x.is_finite() {
                    return Err(invalid("nonfinite flow weight"));
                }
            }
        }
        if c.pos != bytes.len() {
            return Err(invalid("trailing flow bytes"));
        }
        Ok((flow, scale))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::Rng;

    fn tmp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("ferroflow-ckpt-{}-{}.bin", tag, std::process::id()))
    }

    #[test]
    fn flow_preserves_decoder_and_validates_shape() {
        use crate::fpo::VelocityNet;
        let path = tmp_path("vrpi");
        let mut flow = VelocityNet::new(&mut Rng::new(17), 3, 2, 16);
        flow.net.layers.last_mut().unwrap().b[0] = 0.4;
        flow.save_flow(&path, 0.).unwrap();
        let (loaded, scale) = VelocityNet::load_flow(&path, 3, 2).unwrap();
        assert_eq!(scale, 0.);
        assert_eq!(
            loaded.euler_sample(&[0.; 3], 5, &mut Rng::new(4)),
            flow.euler_sample(&[0.; 3], 5, &mut Rng::new(4))
        );
        assert!(VelocityNet::load_flow(&path, 1, 2).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_corrupt_normalization_without_replacing_valid_checkpoint() {
        let path = tmp_path("norm");
        let mut net = ActorCritic::new(&mut Rng::new(4), 2, 1, vec![1.]);
        save(&net, 1., &path).unwrap();
        let legacy = std::fs::read(&path).unwrap();
        assert!(load(&path).unwrap().0.obs_norm.is_none());
        let mut norm = ObsNormalizer::new(2);
        norm.update(&[3., 4.]);
        net.obs_norm = Some(norm);
        save(&net, 1., &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(&legacy));
        net.obs_norm.as_mut().unwrap().count = f64::NAN;
        assert!(save(&net, 1., &path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        for n in legacy.len() + 1..bytes.len() {
            std::fs::write(&path, &bytes[..n]).unwrap();
            assert!(
                load(&path).is_err(),
                "accepted partial extension of length {n}"
            );
        }
        let mut corrupt = bytes;
        let end = corrupt.len();
        corrupt[end - 8..].copy_from_slice(&(-1f64).to_le_bytes());
        std::fs::write(&path, corrupt).unwrap();
        assert!(load(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_corrupt_state() {
        let path = tmp_path("state");
        for case in 0..9 {
            let mut rng = Rng::new(7);
            let mut net = ActorCritic::new(&mut rng, 2, 1, vec![2.]);
            let mut t = 1.;
            match case {
                0 => net.actor.layers[0].w[0] = f32::NAN,
                1 => net.critic.layers[0].mw[0] = f32::INFINITY,
                2 => net.actor.layers[0].vb[0] = -1.,
                3 => t = f32::NAN,
                4 => net.log_std[0] = f32::INFINITY,
                5 => net.act_bound[0] = 0.,
                6 => net.v_log_std[0] = -1.,
                7 => {
                    net.critic.layers.pop();
                }
                _ => {
                    net.actor.layers[1] = Net::new(&mut rng, &[3, 64]).layers.remove(0);
                }
            }
            if case <= 6 {
                assert!(
                    matches!(save(&net, t, &path), Err(e) if e.kind() == io::ErrorKind::InvalidData),
                    "save should reject case {case}"
                );
            }
            write_raw(&net, t, &path).unwrap();
            assert!(
                matches!(load(&path), Err(e) if e.kind() == io::ErrorKind::InvalidData),
                "case {case}"
            );
        }
        std::fs::remove_file(path).unwrap();
    }

    fn perturb(net: &mut Net) {
        for l in net.layers.iter_mut() {
            for v in l.mw.iter_mut() {
                *v = 0.25;
            }
            for v in l.mb.iter_mut() {
                *v = -0.5;
            }
            for v in l.vw.iter_mut() {
                *v = 0.75;
            }
            for v in l.vb.iter_mut() {
                *v = 1.25;
            }
        }
    }

    fn assert_bits_eq(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    fn assert_net_eq(a: &Net, b: &Net) {
        assert_eq!(a.layers.len(), b.layers.len());
        for (la, lb) in a.layers.iter().zip(b.layers.iter()) {
            assert_eq!(la.in_dim, lb.in_dim);
            assert_eq!(la.out_dim, lb.out_dim);
            assert_bits_eq(&la.w, &lb.w);
            assert_bits_eq(&la.b, &lb.b);
            assert_bits_eq(&la.mw, &lb.mw);
            assert_bits_eq(&la.mb, &lb.mb);
            assert_bits_eq(&la.vw, &lb.vw);
            assert_bits_eq(&la.vb, &lb.vb);
        }
    }

    #[test]
    fn roundtrip_preserves_weights_and_adam() {
        let mut rng = Rng::new(7);
        let mut net = ActorCritic::new(&mut rng, 2, 2, vec![2.0, 1.5]);
        perturb(&mut net.actor);
        perturb(&mut net.critic);
        net.log_std = vec![-0.37, 0.19];
        net.m_log_std = vec![0.11, -0.04];
        net.v_log_std = vec![0.23, 0.41];
        let (mean_before, val_before) = net.mean_value(&[0.3, -0.7]);
        let path = tmp_path("roundtrip");
        save(&net, 42.0, &path).unwrap();
        let (loaded, t) = load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(t.to_bits(), 42.0f32.to_bits());
        assert_bits_eq(&loaded.log_std, &net.log_std);
        assert_bits_eq(&loaded.m_log_std, &net.m_log_std);
        assert_bits_eq(&loaded.v_log_std, &net.v_log_std);
        assert_bits_eq(&loaded.act_bound, &net.act_bound);
        assert_net_eq(&loaded.actor, &net.actor);
        assert_net_eq(&loaded.critic, &net.critic);
        let (mean_after, val_after) = loaded.mean_value(&[0.3, -0.7]);
        assert_bits_eq(&mean_after, &mean_before);
        assert_eq!(val_after.to_bits(), val_before.to_bits());
    }

    #[test]
    fn truncated_file_errors() {
        let mut rng = Rng::new(7);
        let net = ActorCritic::new(&mut rng, 2, 1, vec![2.0]);
        let path = tmp_path("truncated");
        save(&net, 1.0, &path).unwrap();
        let data = std::fs::read(&path).unwrap();
        std::fs::write(&path, &data[..data.len() / 2]).unwrap();
        let r = load(&path);
        let _ = std::fs::remove_file(&path);
        assert!(r.is_err());
    }

    #[test]
    fn bad_magic_errors() {
        let path = tmp_path("badmagic");
        std::fs::write(&path, b"NOPE1234").unwrap();
        let r = load(&path);
        let _ = std::fs::remove_file(&path);
        assert!(r.is_err());
    }

    #[test]
    fn rslrl_elu_multilayer_roundtrip() {
        use crate::mlp::Activation;
        let mut rng = Rng::new(99);
        let mut net = ActorCritic::new_with_arch(
            &mut rng,
            5,
            8,
            3,
            vec![1.0; 3],
            &[32, 16, 8],
            &[32, 16, 8],
            Activation::ELU,
            true,
            true,
        );
        net.actor.layer_norms[0].g[0] = 1.37;
        net.actor.layer_norms[0].b[1] = -0.25;
        let obs = [0.4, -0.8, 0.2, -0.1, 0.9];
        let cobs = [0.4, -0.8, 0.2, -0.1, 0.9, -0.5, 0.3, 0.1];
        let mean_before = net.actor.forward(&obs, 1).0;
        let val_before = net.critic.forward(&cobs, 1).0[0];
        let path = tmp_path("rslrl-elu");
        save(&net, 12.0, &path).unwrap();
        let (loaded, step) = load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(step, 12.0);
        assert_eq!(loaded.actor.act, Activation::ELU);
        assert_eq!(loaded.critic.act, Activation::ELU);
        assert!(loaded.actor.has_layer_norm());
        assert!(loaded.critic.has_layer_norm());
        assert_eq!(loaded.actor.layers.len(), 4);
        assert_eq!(loaded.critic.layers.len(), 4);
        assert_bits_eq(&loaded.actor.forward(&obs, 1).0, &mean_before);
        assert_eq!(
            loaded.critic.forward(&cobs, 1).0[0].to_bits(),
            val_before.to_bits()
        );
    }
}
