use std::num::NonZeroUsize;

pub const BATCH_SIZE: usize = 32;
pub const INPUT_DIR: &str = "input";
pub const CROPS_N: NonZeroUsize = NonZeroUsize::new(3).unwrap();
pub const TRAINING_SPLIT: f32 = 0.8;
pub const SAMPLE_RATE: usize = 44100;
pub const CROP_PAD: usize = 5 * SAMPLE_RATE;
pub const CEPSTRAL_N: usize = 13;
// const FILTERS_N: usize = 40;
pub const CACHE_FILE: &str = "cache.bin";

pub const LEARNING_RATE: f64 = 1e-3;
pub const EPOCHS: usize = 50000;
