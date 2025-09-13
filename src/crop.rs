use crate::{consts::*, genre::*, util::*};
use bincode::{Decode, Encode, config::standard, decode_from_std_read, encode_into_std_write};
use rand::{Rng, rng};
use speechsauce::{config::SpeechConfigBuilder, feature::mfcc};
use std::{
    fs::{File, read_dir},
    io::{BufReader, BufWriter},
    path::PathBuf,
};
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_NULL, DecoderOptions},
    formats::FormatOptions,
    io::MediaSourceStream,
    meta::MetadataOptions,
    probe::Hint,
};

#[derive(Encode, Decode)]
pub struct Crop {
    pub genre: Genre,
    pub mfccs: Vec<f32>,
}

impl Crop {
    pub fn mfccs(source: &PathBuf) -> Option<Vec<f32>> {
        let src = File::open(source).unwrap();
        let mss = MediaSourceStream::new(Box::new(src), Default::default());

        let mut hint = Hint::new();
        hint.with_extension("wav");

        let meta_opts: MetadataOptions = Default::default();
        let fmt_opts: FormatOptions = Default::default();

        let probed = match symphonia::default::get_probe().format(&hint, mss, &fmt_opts, &meta_opts)
        {
            Ok(probed) => probed,
            Err(_) => return None,
        };

        let mut format = probed.format;

        let track = format
            .tracks()
            .iter()
            .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
            .unwrap()
            .clone();

        let dec_opts: DecoderOptions = Default::default();

        let mut decoder = symphonia::default::get_codecs()
            .make(&track.codec_params, &dec_opts)
            .unwrap();

        let track_id = track.id;

        let mut samples = vec![];

        while let Ok(packet) = format.next_packet() {
            if packet.track_id() != track_id {
                continue;
            }

            let decoded = decoder.decode(&packet).unwrap();

            let spec = decoded.spec();
            assert_eq!(spec.rate as usize, SAMPLE_RATE);

            let channels_n = spec.channels.count();

            let duration = decoded.capacity();

            let mut buf = SampleBuffer::<f32>::new(duration as u64, *spec);
            buf.copy_interleaved_ref(decoded);

            let buf_samples = buf.samples();

            for sample in buf_samples.chunks_exact(channels_n) {
                let mono = sample.iter().sum::<f32>() / sample.len() as f32;
                samples.push(mono);
            }
        }

        assert!(samples.len() >= CROP_PAD);

        let crop_start = rng().random_range(0..samples.len() - CROP_PAD);
        let slice = &mut samples[crop_start..crop_start + CROP_PAD];

        let rms: f32 =
            (slice.iter().map(|x| x.powi(2)).sum::<f32>() / slice.len() as f32).sqrt() + 1e-8;
        for sample in slice.iter_mut() {
            *sample /= rms;
        }
        let config = SpeechConfigBuilder::new(SAMPLE_RATE)
            .frame_length(0.02)
            .frame_stride(0.03)
            .fft_points(1 << 10)
            .num_cepstral(CEPSTRAL_N)
            .build();

        let mfcc = mfcc((&slice).into(), &config);
        let mut mfcc_total = mfcc.into_raw_vec();

        mfcc_total.truncate(prev_divisible(mfcc_total.len(), CEPSTRAL_N));

        assert_eq!(
            mfcc_total.len() % CEPSTRAL_N,
            0,
            "MFCC length not divisible by CEPSTRAL_N"
        );

        Some(mfcc_total)
    }

    pub fn fetch() -> Vec<Vec<Crop>> {
        let file = File::open(CACHE_FILE).unwrap();
        let mut reader = BufReader::new(file);
        decode_from_std_read(&mut reader, standard()).unwrap()
    }

    pub fn prepare() -> Vec<Vec<Crop>> {
        let mut audios = vec![];
        for entry in read_dir(INPUT_DIR).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let name = path.file_name().unwrap();
            let genre = Genre::from_string(name.to_str().unwrap());

            for audio_entry in read_dir(path).unwrap() {
                let mut crops = Vec::with_capacity(CROPS_N.get());
                let audio_entry = audio_entry.unwrap();
                let audio_path = audio_entry.path();
                for _ in 0..CROPS_N.get() {
                    match Crop::mfccs(&audio_path) {
                        Some(mfccs) => {
                            crops.push(Crop { genre, mfccs });
                        }
                        None => {
                            println!("A file has been ignored.")
                        }
                    }
                }

                audios.push(crops);
            }
        }

        audios
    }

    pub fn save(audios: &[Vec<Crop>]) {
        let file = File::create(CACHE_FILE).unwrap();
        let mut writer = BufWriter::new(file);
        encode_into_std_write(audios, &mut writer, standard()).unwrap();
    }
}
