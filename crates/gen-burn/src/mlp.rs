//! Trainable Burn implementation of the portable MLP specification.
use crate::{
    fpo_backend::read,
    policy::{export_linear, import_linear},
};
use burn::{
    module::Param,
    nn::{LayerNorm, LayerNormConfig, Linear},
    prelude::*,
    tensor::activation::{elu, relu, silu},
};
use ferroflow::mlp::{Activation, MlpSpec, MlpWeights, NormWeights};
#[derive(Module, Debug)]
pub struct BurnMlp {
    pub(crate) layers: Vec<Linear>,
    norms: Vec<LayerNorm>,
    #[module(skip)]
    spec: MlpSpec,
}
impl BurnMlp {
    pub fn from_weights(w: &MlpWeights, d: &Device) -> std::io::Result<Self> {
        w.validate()?;
        let layers = w.layers.iter().map(|l| import_linear(l, d)).collect();
        let norms = w
            .norms
            .iter()
            .map(|n| {
                let width = n.gamma.len();
                let mut layer = LayerNormConfig::new(width).init(d);
                layer.gamma = Param::from_data(TensorData::new(n.gamma.clone(), [width]), d);
                layer.beta = Some(Param::from_data(
                    TensorData::new(n.beta.clone(), [width]),
                    d,
                ));
                layer
            })
            .collect();
        Ok(Self {
            layers,
            norms,
            spec: w.spec.clone(),
        })
    }
    pub fn weights(&self) -> MlpWeights {
        MlpWeights {
            spec: self.spec.clone(),
            layers: self.layers.iter().map(export_linear).collect(),
            norms: self
                .norms
                .iter()
                .map(|n| NormWeights {
                    gamma: read(n.gamma.val()),
                    beta: read(n.beta.as_ref().unwrap().val()),
                })
                .collect(),
        }
    }
    pub(crate) fn affine(&self) -> impl Iterator<Item = &Param<Tensor<1>>> {
        self.norms
            .iter()
            .flat_map(|n| [&n.gamma, n.beta.as_ref().unwrap()])
    }
    pub fn forward(&self, mut x: Tensor<2>) -> Tensor<2> {
        let (last, hidden) = self.layers.split_last().unwrap();
        for (i, l) in hidden.iter().enumerate() {
            x = l.forward(x);
            if let Some(n) = self.norms.get(i) {
                x = n.forward(x);
            }
            x = match self.spec.act {
                Activation::Tanh => x.tanh(),
                Activation::Silu => silu(x),
                Activation::Relu => relu(x),
                Activation::Elu => elu(x, 1.),
            };
        }
        last.forward(x)
    }
}

#[cfg(all(test, feature = "cpu"))]
#[test]
fn native_forward_and_autograd_agree() {
    use crate::fpo_backend::upload;
    use ferroflow::{env::Rng, mlp::Net};
    let d = Device::flex().autodiff();
    let x = [0.3, -0.6, 1.2, 0.7, 0.2, -0.4];
    for act in [
        Activation::Elu,
        Activation::Tanh,
        Activation::Relu,
        Activation::Silu,
    ] {
        let spec = MlpSpec {
            in_dim: 3,
            hidden_dims: vec![8, 5],
            out_dim: 2,
            act,
            layer_norm: true,
        };
        let mut net = Net::from_spec(&mut Rng::new(73), &spec);
        net.layer_norms[0].g[1] = 0.7;
        net.layer_norms[1].b[0] = -0.3;
        let model = BurnMlp::from_weights(&net.weights(), &d).unwrap().train();
        let input = upload(&x, [2, 3], &d).require_grad();
        let y = model.forward(input.clone());
        let (expected, cache) = net.forward(&x, 2);
        let err = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite());
                    (x - y).abs()
                })
                .fold(0f32, f32::max)
        };
        let forward = err(&expected, &read(y.clone()));
        let grads = y.sum().backward();
        let dx = read(input.grad(&grads).unwrap());
        let native = net.backward(&cache, 2, &[1.; 4]);
        let gradient = err(&dx, &native);
        eprintln!("{act:?} max forward {forward} max gradient {gradient}");
        assert!(forward < 1e-5 && gradient < 1e-4);
        let i = dx.iter().position(|v| v.abs() > 0.01).unwrap();
        let value = |h: f32| {
            let mut z = x;
            z[i] += h;
            net.forward_eval(&z, 2).iter().sum::<f32>()
        };
        let fd = (value(0.001) - value(-0.001)) / 0.002;
        assert!((dx[i] - fd).abs() < 0.002, "{act:?} {} vs {fd}", dx[i]);
    }
}
