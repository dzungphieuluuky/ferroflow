//! FFCK v5 with optional external Adam state. Versions 1–4 are read only.
use crate::env::ObsNormalizer;
use crate::mlp::{ActorCritic, LayerNorm, Lin, Net};
use crate::mlp::{Adam, FlowWeights};
use ferroflow_kernels::codec::{Reader, Writer, FFCK, POLICY};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

const MAGIC: &[u8] = b"FFCK";
const LAST_LEGACY_VERSION: u8 = 4;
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
fn act_from_u8(v: u8) -> io::Result<crate::mlp::Activation> {
    match v {
        0 => Ok(crate::mlp::Activation::Tanh),
        1 => Ok(crate::mlp::Activation::Relu),
        2 => Ok(crate::mlp::Activation::Silu),
        3 => Ok(crate::mlp::Activation::Elu),
        _ => Err(invalid("unknown activation id")),
    }
}

fn load_net(c: &mut Cur, opt: &mut Adam, has_act: bool, has_ln: bool) -> io::Result<Net> {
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
        opt.m.extend(mw);
        opt.m.extend(mb);
        opt.v.extend(vw);
        opt.v.extend(vb);
        layers.push(Lin::from_state(nin, nout, w, b));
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
                opt.m.extend(mg);
                opt.m.extend(mb);
                opt.v.extend(vg);
                opt.v.extend(vb);
                layer_norms.push(LayerNorm::from_state(d, g, b));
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
fn load_norm(c: &mut Cur, dim: usize) -> io::Result<ObsNormalizer> {
    let mut norm = ObsNormalizer::new(dim);
    norm.clip = c.f32()?;
    for x in std::iter::once(&mut norm.count)
        .chain(&mut norm.mean)
        .chain(&mut norm.m2)
    {
        *x = f64::from_le_bytes(c.take(8)?.try_into().unwrap());
    }
    norm.validate(dim)?;
    Ok(norm)
}
fn validate(net: &ActorCritic, opt: &Adam) -> io::Result<()> {
    if !net.parameters_are_finite()
        || !opt.is_valid(net.parameter_count())
        || net.actor.layers.last().map(|l| l.out_dim) != Some(net.act_bound.len())
        || net.critic.layers.last().map(|l| l.out_dim) != Some(1)
        || net.act_bound.iter().any(|&v| v <= 0.)
        || net.std_devs().iter().any(|&s| !s.powi(2).is_normal())
    {
        return Err(invalid("invalid policy or optimizer state"));
    }
    if net.obs_norm.is_none() && net.critic_obs_norm.is_some()
        || net.obs_norm.is_some()
            && net.critic_obs_norm.is_none()
            && net.actor.layers[0].in_dim != net.critic.layers[0].in_dim
    {
        return Err(invalid("inconsistent observation normalization"));
    }
    Ok(())
}
pub fn save(net: &ActorCritic, opt: &Adam, path: &Path) -> io::Result<()> {
    validate(net, opt)?;
    let mut w = Writer::new(FFCK, POLICY);
    w.mlp(&net.actor.weights())?;
    w.mlp(&net.critic.weights())?;
    w.tensor(b"BNDS", &net.act_bound)?;
    w.tensor(b"LSTD", &net.log_std)?;
    w.normalizer(net.obs_norm.as_ref(), net.actor.layers[0].in_dim)?;
    w.normalizer(net.critic_obs_norm.as_ref(), net.critic.layers[0].in_dim)?;
    w.byte((!opt.m.is_empty()) as u8);
    if !opt.m.is_empty() {
        w.size(opt.steps)?;
        w.tensor(b"ADAM", &opt.m)?;
        w.tensor(b"ADAV", &opt.v)?;
    }
    let data = w.finish();
    write_atomic(path, |out| out.write_all(&data))
}
pub fn load(path: &Path) -> io::Result<(ActorCritic, Adam)> {
    let data = std::fs::read(path)?;
    if !data.starts_with(FFCK) {
        return load_legacy(&data);
    }
    let mut r = Reader::new(&data, FFCK, POLICY)?;
    let actor = Net::from_weights(r.network()?)?;
    let critic = Net::from_weights(r.network()?)?;
    let ad = actor.layers.last().unwrap().out_dim;
    let bounds = r.tensor(b"BNDS", ad)?;
    let mut net = ActorCritic::from_parts(actor, critic, r.tensor(b"LSTD", ad)?, bounds);
    net.obs_norm = r.normalizer(net.actor.layers[0].in_dim)?;
    net.critic_obs_norm = r.normalizer(net.critic.layers[0].in_dim)?;
    let n = net.parameter_count();
    let opt = match r.byte()? {
        0 => Adam::default(),
        1 => Adam {
            steps: r.size()?,
            m: r.tensor(b"ADAM", n)?,
            v: r.tensor(b"ADAV", n)?,
        },
        _ => return Err(invalid("bad optimizer flag")),
    };
    r.finish()?;
    validate(&net, &opt)?;
    Ok((net, opt))
}
fn load_legacy(data: &[u8]) -> io::Result<(ActorCritic, Adam)> {
    let mut c = Cur { b: data, pos: 0 };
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
        2 | 3 | LAST_LEGACY_VERSION => {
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
    let mut opt = Adam::default();
    let actor = load_net(&mut c, &mut opt, has_act, has_ln)?;
    let critic = load_net(&mut c, &mut opt, has_act, has_ln)?;

    if actor.layers.last().unwrap().out_dim != nb || critic.layers.last().unwrap().out_dim != 1 {
        return Err(invalid("inconsistent actor or critic dimensions"));
    }
    let mut net = ActorCritic::from_parts(actor, critic, log_std, act_bound);
    opt.m.extend(m_log_std);
    opt.v.extend(v_log_std);
    if version == LAST_LEGACY_VERSION && c.pos != data.len() {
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
    if !adam_t.is_finite() || adam_t < 1. || adam_t.fract() != 0. || adam_t > u32::MAX as f32 {
        return Err(invalid("invalid Adam time"));
    }
    opt.steps = adam_t as usize - 1;
    validate(&net, &opt)?;
    Ok((net, opt))
}
// Fixed-architecture flow weights for fine-tuning. No Adam history or replay.
impl crate::fpo::VelocityNet {
    pub fn save_flow(&self, path: &Path, noise_scale: f32) -> io::Result<()> {
        let data = self.weights().encode(FFCK, noise_scale)?;
        write_atomic(path, |w| w.write_all(&data))
    }

    pub fn load_flow(path: &Path, od: usize, ad: usize) -> io::Result<(Self, f32)> {
        let bytes = std::fs::read(path)?;
        if bytes.starts_with(FFCK) {
            let (w, scale) = FlowWeights::decode(&bytes, FFCK)?;
            if w.obs_dim != od || w.chunk_dim != ad {
                return Err(invalid("flow dimensions mismatch"));
            }
            return Ok((Self::from_weights(w)?, scale));
        }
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
    fn migrate_legacy_policy_moments() {
        for version in 1..=4 {
            let mut bytes = b"FFCK".to_vec();
            bytes.push(version);
            bytes.extend(3f32.to_le_bytes());
            let floats = |b: &mut Vec<u8>, v: &[f32]| {
                for x in v {
                    b.extend(x.to_le_bytes());
                }
            };
            if version == 1 {
                floats(&mut bytes, &[0., 5., 10.]);
                bytes.extend(1u32.to_le_bytes());
                floats(&mut bytes, &[2.]);
            } else {
                bytes.extend(1u32.to_le_bytes());
                floats(&mut bytes, &[2., 0., 5., 10.]);
            }
            for i in [1., 3.] {
                if version >= 3 {
                    bytes.push(3);
                }
                for _ in 0..3 {
                    bytes.extend(1u32.to_le_bytes());
                }
                floats(&mut bytes, &[0.25, -0.5, i, i + 1., i + 5., i + 6.]);
                if version == 4 {
                    bytes.push(0);
                }
            }
            if version == 4 {
                bytes.extend(b"NORM");
                bytes.push(0);
                bytes.extend(10f32.to_le_bytes());
                for x in [2f64, 3., 4.] {
                    bytes.extend(x.to_le_bytes());
                }
            }
            let (net, opt) = load_legacy(&bytes).unwrap();
            assert_eq!(net.obs_norm.is_some(), version == 4);
            assert_eq!(opt.steps(), 2);
            assert_eq!(opt.m, [1., 2., 3., 4., 5.]);
            assert_eq!(opt.v, [6., 7., 8., 9., 10.]);
        }
    }

    #[test]
    fn legacy_flow_is_read_only() {
        let path = tmp_path("legacy-flow");
        let flow = crate::fpo::VelocityNet::new(&mut Rng::new(5), 2, 1, 4);
        for version in [1, 2] {
            let mut bytes = b"FFVW".to_vec();
            bytes.push(version);
            if version == 2 {
                bytes.extend(0f32.to_le_bytes());
            }
            for dim in [2u32, 1, 4] {
                bytes.extend(dim.to_le_bytes());
            }
            for layer in &flow.net.layers {
                for x in layer.w.iter().chain(&layer.b) {
                    bytes.extend(x.to_le_bytes());
                }
            }
            std::fs::write(&path, bytes).unwrap();
            let (restored, scale) = crate::fpo::VelocityNet::load_flow(&path, 2, 1).unwrap();
            assert_eq!(restored.weights(), flow.weights());
            assert_eq!(scale, if version == 1 { 1. } else { 0. });
            restored.save_flow(&path, scale).unwrap();
            assert!(std::fs::read(&path).unwrap().starts_with(FFCK));
        }
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn flow_preserves_decoder_and_validates_shape() {
        use crate::fpo::VelocityNet;
        let path = tmp_path("vrpi");
        let mut flow = VelocityNet::new(&mut Rng::new(17), 3, 2, 16);
        flow.net.layers.last_mut().unwrap().b[0] = 0.4;
        flow.obs_norm = Some(ObsNormalizer::new(3));
        flow.save_flow(&path, 0.).unwrap();
        let (loaded, scale) = VelocityNet::load_flow(&path, 3, 2).unwrap();
        assert_eq!(scale, 0.);
        assert_eq!(loaded.weights(), flow.weights());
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
        save(&net, &Adam::default(), &path).unwrap();
        let legacy = std::fs::read(&path).unwrap();
        assert!(load(&path).unwrap().0.obs_norm.is_none());
        let mut norm = ObsNormalizer::new(2);
        norm.update(&[3., 4.]);
        net.obs_norm = Some(norm);
        save(&net, &Adam::default(), &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(FFCK));
        net.obs_norm.as_mut().unwrap().count = f64::NAN;
        assert!(save(&net, &Adam::default(), &path).is_err());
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
        corrupt[end - 10..end - 2].copy_from_slice(&(-1f64).to_le_bytes());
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
            let mut opt = Adam::default();
            opt.step_policy(&mut net, 0., 0.);
            match case {
                0 => net.actor.layers[0].w[0] = f32::NAN,
                1 => opt.m[0] = f32::INFINITY,
                2 => opt.v[0] = -1.,
                3 => {
                    opt.m.pop();
                }
                4 => net.log_std[0] = f32::INFINITY,
                5 => net.act_bound[0] = 0.,
                6 => *opt.v.last_mut().unwrap() = -1.,
                7 => {
                    net.critic.layers.pop();
                }
                _ => {
                    net.actor.layers[1] = Net::new(&mut rng, &[3, 64]).layers.remove(0);
                }
            }
            assert!(save(&net, &opt, &path).is_err(), "case {case}");
        }
        let mut net = ActorCritic::new(&mut Rng::new(7), 2, 1, vec![2.]);
        let mut opt = Adam::default();
        opt.step_policy(&mut net, 0., 0.);
        save(&net, &opt, &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        for (tag, v) in [
            (b"WGHT", f32::NAN),
            (b"BNDS", 0.),
            (b"LSTD", f32::INFINITY),
            (b"ADAV", -1.),
            (b"ADAM", f32::INFINITY),
        ] {
            let mut bad = bytes.clone();
            let i = bad.windows(4).position(|b| b == tag).unwrap() + 8;
            bad[i..i + 4].copy_from_slice(&v.to_le_bytes());
            std::fs::write(&path, bad).unwrap();
            assert!(load(&path).is_err());
        }
        std::fs::remove_file(path).unwrap();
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
        }
    }

    #[test]
    fn roundtrip_preserves_weights_and_adam() {
        let mut rng = Rng::new(7);
        let mut net = ActorCritic::new(&mut rng, 2, 2, vec![2.0, 1.5]);
        net.log_std = vec![-0.37, 0.19];
        let (mean_before, val_before) = net.mean_value(&[0.3, -0.7]);
        let path = tmp_path("roundtrip");
        let opt = Adam {
            steps: 41,
            m: (0..net.parameter_count())
                .map(|i| i as f32 * 0.01)
                .collect(),
            v: vec![0.25; net.parameter_count()],
        };
        save(&net, &opt, &path).unwrap();
        let (loaded, t) = load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(t, opt);
        assert_bits_eq(&loaded.log_std, &net.log_std);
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
        save(&net, &Adam::default(), &path).unwrap();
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
            Activation::Elu,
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
        save(&net, &Adam::default(), &path).unwrap();
        let (loaded, step) = load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(step.steps(), 0);
        assert_eq!(loaded.actor.act, Activation::Elu);
        assert_eq!(loaded.critic.act, Activation::Elu);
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
