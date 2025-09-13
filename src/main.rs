mod consts;
mod crop;
mod genre;
mod lazy;
mod util;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{
    AdamW, Conv1d, Conv1dConfig, Dropout, Linear, Module, Optimizer, VarBuilder, VarMap, conv1d,
    linear, loss::cross_entropy,
};
use consts::*;
use crop::*;
use genre::*;
use lazy::*;
use rand::{rng, seq::SliceRandom};
use std::fs::exists;

struct Model {
    conv1: Conv1d,
    conv2: Conv1d,
    linear1: Linear,
    dropout1: Dropout,
    linear2: Linear,
}

impl Model {
    fn new(vs: VarBuilder) -> Result<Self> {
        let cfg = |kernel_size| Conv1dConfig {
            padding: kernel_size / 2,
            stride: 1,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };

        let conv1 = conv1d(CEPSTRAL_N, 64, 5, cfg(5_usize), vs.pp("conv1"))?;

        let conv2 = conv1d(64, 128, 3, cfg(3_usize), vs.pp("conv2"))?;

        let linear1 = linear(128, 64, vs.pp("linear1"))?;
        let dropout1 = Dropout::new(0.3);
        let linear2 = linear(64, Genre::GENRES_N as usize, vs.pp("linear2"))?;

        Ok(Self {
            conv1,
            conv2,
            linear1,
            dropout1,
            linear2,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let x = self.conv1.forward(xs)?.gelu()?;
        let x = self.conv2.forward(&x)?.gelu()?;
        let x = x.mean(2)?;
        let x = self.linear1.forward(&x)?.gelu()?;
        let x = self.dropout1.forward(&x, true)?;
        self.linear2.forward(&x)
    }
}

fn validate_model(model: &Model, validation_data: &[&Crop], device: &Device) -> f32 {
    let mut correct = 0;
    let mut total = 0;

    let seq_len = INPUT_SIZE.get().unwrap() / CEPSTRAL_N;

    for crop in validation_data {
        let input =
            Tensor::from_vec(crop.mfccs.to_vec(), (1, CEPSTRAL_N, seq_len), device).unwrap();

        let logits = model.forward(&input).unwrap();
        let pred = logits.argmax(1).unwrap().squeeze(0).unwrap();
        let pred_class = pred.to_scalar::<u32>().unwrap();

        if pred_class == crop.genre.index() {
            correct += 1;
        }
        total += 1;
    }

    correct as f32 / total as f32
}

fn main() {
    let mut audios;
    if exists(CACHE_FILE).unwrap() {
        audios = Crop::fetch();
    } else {
        audios = Crop::prepare();
        Crop::save(&audios);
    }
    let _ = INPUT_SIZE.set(audios[0][0].mfccs.len());

    let mut rng = rng();
    audios.shuffle(&mut rng);

    let (training, validation) = audios.split_at((audios.len() as f32 * TRAINING_SPLIT) as usize);
    let training: Vec<&Crop> = training.iter().flatten().collect();
    let validation: Vec<&Crop> = validation.iter().flatten().collect();

    let device = Device::Cpu;

    let varmap = VarMap::new();
    let vs = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = Model::new(vs).unwrap();
    let mut adam = AdamW::new_lr(varmap.all_vars(), LEARNING_RATE).unwrap();

    for epoch in 0..EPOCHS {
        let mut total_loss = 0.0;
        let mut batch_count = 0;

        let mut indices: Vec<usize> = (0..training.len()).collect();
        indices.shuffle(&mut rng);

        for i in (0..indices.len()).step_by(BATCH_SIZE) {
            let batch_indices = &indices[i..(i + BATCH_SIZE).min(indices.len())];
            let batch: Vec<&Crop> = batch_indices.iter().map(|&idx| training[idx]).collect();

            let mut batch_inputs = Vec::with_capacity(batch.len() * INPUT_SIZE.get().unwrap());
            let mut batch_targets = Vec::with_capacity(batch.len());

            for crop in &batch {
                batch_inputs.extend_from_slice(&crop.mfccs);
                batch_targets.push(crop.genre.index());
            }

            let seq_len = INPUT_SIZE.get().unwrap() / CEPSTRAL_N;

            let x_train =
                Tensor::from_vec(batch_inputs, (batch.len(), CEPSTRAL_N, seq_len), &device)
                    .unwrap();
            let y_train = Tensor::from_vec(batch_targets, batch.len(), &device).unwrap();

            let logits = model.forward(&x_train).unwrap();
            let loss = cross_entropy(&logits, &y_train).unwrap();
            adam.backward_step(&loss).unwrap();

            total_loss += loss.to_scalar::<f32>().unwrap();
            batch_count += 1;
        }

        let val_acc = validate_model(&model, &validation, &device);
        println!(
            "Epoch {epoch}: Avg Loss = {:.6}, Val Acc = {:.4}",
            total_loss / batch_count as f32,
            val_acc
        );
    }
}
