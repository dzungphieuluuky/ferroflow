//! Little-endian tensor table. Each role and element count must match the spec.
use crate::model::*;
use std::io::{self, Result};
pub const FFCK: &[u8; 5] = b"FFCK\x05";
pub const FFIF: &[u8; 5] = b"FFIF\x02";
pub const POLICY: u8 = 1;
pub const FLOW: u8 = 2;
fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid FerroFlow tensor table")
}
fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}
fn dimension(n: usize) -> Result<()> {
    check((1..=100_000).contains(&n))
}
fn finite(xs: &[f32]) -> bool {
    xs.iter().all(|x| x.is_finite())
}
fn layout(spec: &MlpSpec, layers: &[LinearWeights], norms: &[NormWeights]) -> Result<()> {
    check(
        spec.hidden_dims.len() < 64
            && layers.len() == spec.hidden_dims.len() + 1
            && (!spec.layer_norm || layers.len() > 1)
            && norms.len()
                == if spec.layer_norm {
                    spec.hidden_dims.len()
                } else {
                    0
                },
    )?;
    for n in spec.dims() {
        dimension(n)?;
    }
    for ((l, i), o) in layers.iter().zip(spec.dims()).zip(spec.dims().skip(1)) {
        check(
            l.in_dim == i
                && l.out_dim == o
                && i.checked_mul(o) == Some(l.w.len())
                && l.b.len() == o
                && finite(&l.w)
                && finite(&l.b),
        )?;
    }
    for (n, &d) in norms.iter().zip(&spec.hidden_dims) {
        check(n.gamma.len() == d && n.beta.len() == d && finite(&n.gamma) && finite(&n.beta))?;
    }
    Ok(())
}
impl MlpWeights {
    pub fn validate(&self) -> Result<()> {
        layout(&self.spec, &self.layers, &self.norms)
    }
}
impl ObsNormalizer {
    pub fn validate(&self, d: usize) -> Result<()> {
        check(
            self.mean.len() == d
                && self.m2.len() == d
                && self.count.is_finite()
                && self.count > 0.
                && self.clip.is_finite()
                && self.clip > 0.
                && self.mean.iter().all(|x| x.is_finite())
                && self.m2.iter().all(|&x| x.is_finite() && x >= 0.),
        )
    }
}
impl FlowWeights {
    pub fn validate(&self) -> Result<()> {
        dimension(self.obs_dim)?;
        dimension(self.chunk_dim)?;
        if let Some(n) = &self.obs_norm {
            n.validate(self.obs_dim)?;
        }
        layout(&self.spec().mlp(), &self.layers, &[])
    }
    pub fn encode(&self, magic: &[u8; 5], noise_scale: f32) -> Result<Vec<u8>> {
        self.validate()?;
        check(
            matches!(noise_scale, 0. | 1.)
                && (magic == FFCK || (magic == FFIF && noise_scale == 1.)),
        )?;
        let mut w = Writer::new(magic, FLOW);
        w.size(self.obs_dim)?;
        w.size(self.chunk_dim)?;
        w.network(&self.spec().mlp(), &self.layers, &[])?;
        w.normalizer(self.obs_norm.as_ref(), self.obs_dim)?;
        if magic == FFCK {
            w.tensor(b"NOIS", &[noise_scale])?;
        }
        Ok(w.finish())
    }
    pub fn decode(bytes: &[u8], magic: &[u8; 5]) -> Result<(Self, f32)> {
        let mut r = Reader::new(bytes, magic, FLOW)?;
        let obs_dim = r.dim()?;
        let chunk_dim = r.dim()?;
        let m = r.network()?;
        check(
            m.spec.in_dim == obs_dim + chunk_dim + TIME_DIM
                && m.spec.out_dim == chunk_dim
                && m.spec.act == Activation::Silu
                && !m.spec.layer_norm,
        )?;
        let obs_norm = r.normalizer(obs_dim)?;
        let scale = if magic == FFCK {
            r.tensor(b"NOIS", 1)?[0]
        } else {
            1.
        };
        check(matches!(scale, 0. | 1.))?;
        r.finish()?;
        Ok((
            Self {
                obs_dim,
                chunk_dim,
                layers: m.layers,
                obs_norm,
            },
            scale,
        ))
    }
}
pub struct Writer(Vec<u8>);
impl Writer {
    pub fn new(magic: &[u8; 5], kind: u8) -> Self {
        let mut w = Self(magic.to_vec());
        w.byte(kind);
        w
    }
    pub fn finish(self) -> Vec<u8> {
        self.0
    }
    pub fn byte(&mut self, v: u8) {
        self.0.push(v)
    }
    pub fn size(&mut self, v: usize) -> Result<()> {
        self.0
            .extend(u32::try_from(v).map_err(|_| invalid())?.to_le_bytes());
        Ok(())
    }
    pub fn tensor(&mut self, tag: &[u8; 4], v: &[f32]) -> Result<()> {
        check(finite(v))?;
        self.0.extend(tag);
        self.size(v.len())?;
        for x in v {
            self.0.extend(x.to_le_bytes());
        }
        Ok(())
    }
    pub fn mlp(&mut self, m: &MlpWeights) -> Result<()> {
        self.network(&m.spec, &m.layers, &m.norms)
    }
    fn network(
        &mut self,
        s: &MlpSpec,
        layers: &[LinearWeights],
        norms: &[NormWeights],
    ) -> Result<()> {
        layout(s, layers, norms)?;
        self.byte(s.act as u8);
        self.byte(s.layer_norm as u8);
        self.byte(layers.len() as u8);
        for d in s.dims() {
            self.size(d)?;
        }
        for l in layers {
            self.tensor(b"WGHT", &l.w)?;
            self.tensor(b"BIAS", &l.b)?;
        }
        for n in norms {
            self.tensor(b"GAIN", &n.gamma)?;
            self.tensor(b"SHFT", &n.beta)?;
        }
        Ok(())
    }
    pub fn normalizer(&mut self, n: Option<&ObsNormalizer>, d: usize) -> Result<()> {
        self.byte(n.is_some() as u8);
        if let Some(n) = n {
            n.validate(d)?;
            self.tensor(b"CLIP", &[n.clip])?;
            self.0.extend(b"NORM");
            self.size(1 + 2 * d)?;
            for x in std::iter::once(&n.count).chain(&n.mean).chain(&n.m2) {
                self.0.extend(x.to_le_bytes());
            }
        }
        Ok(())
    }
}
pub struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8], magic: &[u8; 5], kind: u8) -> Result<Self> {
        let mut r = Self(bytes);
        check(r.take(5)? == magic && r.byte()? == kind)?;
        Ok(r)
    }
    pub fn finish(self) -> Result<()> {
        check(self.0.is_empty())
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n).ok_or_else(invalid)?;
        self.0 = b;
        Ok(a)
    }
    pub fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn size(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn dim(&mut self) -> Result<usize> {
        let d = self.size()?;
        dimension(d)?;
        Ok(d)
    }
    pub fn tensor(&mut self, tag: &[u8; 4], n: usize) -> Result<Vec<f32>> {
        check(self.take(4)? == tag && self.size()? == n)?;
        let v: Vec<_> = self
            .take(n.checked_mul(4).ok_or_else(invalid)?)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect();
        check(finite(&v))?;
        Ok(v)
    }
    pub fn network(&mut self) -> Result<MlpWeights> {
        let act = match self.byte()? {
            0 => Activation::Tanh,
            1 => Activation::Relu,
            2 => Activation::Silu,
            3 => Activation::Elu,
            _ => return Err(invalid()),
        };
        let ln = self.byte()?;
        let n = self.byte()? as usize;
        check((1..=64).contains(&n) && ln <= 1 && (ln == 0 || n > 1))?;
        let dims = (0..=n).map(|_| self.dim()).collect::<Result<Vec<_>>>()?;
        let spec = MlpSpec {
            in_dim: dims[0],
            hidden_dims: dims[1..n].to_vec(),
            out_dim: dims[n],
            act,
            layer_norm: ln == 1,
        };
        let mut layers = Vec::new();
        for pair in dims.windows(2) {
            let (i, o) = (pair[0], pair[1]);
            layers.push(LinearWeights {
                in_dim: i,
                out_dim: o,
                w: self.tensor(b"WGHT", i.checked_mul(o).ok_or_else(invalid)?)?,
                b: self.tensor(b"BIAS", o)?,
            });
        }
        let mut norms = Vec::new();
        if spec.layer_norm {
            for &d in &spec.hidden_dims {
                norms.push(NormWeights {
                    gamma: self.tensor(b"GAIN", d)?,
                    beta: self.tensor(b"SHFT", d)?,
                });
            }
        }
        Ok(MlpWeights {
            spec,
            layers,
            norms,
        })
    }
    pub fn normalizer(&mut self, d: usize) -> Result<Option<ObsNormalizer>> {
        match self.byte()? {
            0 => return Ok(None),
            1 => (),
            _ => return Err(invalid()),
        }
        dimension(d)?;
        let clip = self.tensor(b"CLIP", 1)?[0];
        check(self.take(4)? == b"NORM" && self.size()? == 1 + 2 * d)?;
        let mut n = ObsNormalizer::new(d);
        n.clip = clip;
        for x in std::iter::once(&mut n.count)
            .chain(&mut n.mean)
            .chain(&mut n.m2)
        {
            *x = f64::from_le_bytes(self.take(8)?.try_into().unwrap());
        }
        n.validate(d)?;
        Ok(Some(n))
    }
}
