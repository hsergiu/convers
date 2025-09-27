use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::runtime::Runtime;

/// High-performance audio buffer manager
#[pyclass(unsendable)]
struct AudioBuffer {
    buffer: Arc<Mutex<VecDeque<f32>>>,
    playback_buffer: Arc<Mutex<VecDeque<f32>>>,
    sample_rate: usize,
    chunk_size: usize,
    max_buffer_len: usize,
    input_stream: Arc<Mutex<Option<cpal::Stream>>>,
    output_stream: Arc<Mutex<Option<cpal::Stream>>>,
    output_sample_rate: Arc<AtomicUsize>,
    output_channels: Arc<AtomicUsize>,
    playback_active: Arc<AtomicBool>,
    playback_id: Arc<AtomicUsize>,
}

#[pymethods]
impl AudioBuffer {
    #[new]
    fn new(sample_rate: usize, chunk_size: usize) -> Self {
        let max_buffer_len = sample_rate * 5;
        Self {
            buffer: Arc::new(Mutex::new(VecDeque::with_capacity(max_buffer_len))),
            playback_buffer: Arc::new(Mutex::new(VecDeque::new())),
            sample_rate,
            chunk_size,
            max_buffer_len,
            input_stream: Arc::new(Mutex::new(None)),
            output_stream: Arc::new(Mutex::new(None)),
            output_sample_rate: Arc::new(AtomicUsize::new(sample_rate)),
            output_channels: Arc::new(AtomicUsize::new(1)),
            playback_active: Arc::new(AtomicBool::new(false)),
            playback_id: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn start_stream(&self) -> PyResult<()> {
        self.ensure_input_stream()
    }

    fn stop_stream(&self) -> PyResult<()> {
        let mut stream_guard = self.input_stream.lock().unwrap();
        *stream_guard = None;
        self.buffer.lock().unwrap().clear();

        {
            let mut output_guard = self.output_stream.lock().unwrap();
            if let Some(stream) = output_guard.take() {
                if let Err(err) = stream.pause() {
                    eprintln!("Failed to pause output stream: {}", err);
                }
            }
        }

        self.playback_buffer.lock().unwrap().clear();
        self.playback_active.store(false, Ordering::SeqCst);
        self.playback_id.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn clear_buffer(&self) -> PyResult<()> {
        self.buffer.lock().unwrap().clear();
        self.playback_buffer.lock().unwrap().clear();
        self.playback_active.store(false, Ordering::SeqCst);
        self.playback_id.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn stop_playback(&self) -> PyResult<()> {
        self.playback_buffer.lock().unwrap().clear();
        self.playback_active.store(false, Ordering::SeqCst);
        self.playback_id.fetch_add(1, Ordering::SeqCst);

        let guard = self.output_stream.lock().unwrap();
        if let Some(stream) = guard.as_ref() {
            stream.pause().map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("Pause error: {}", e))
            })?;
        }
        drop(guard);

        Ok(())
    }

    fn is_playback_active(&self) -> PyResult<bool> {
        Ok(self.playback_active.load(Ordering::SeqCst))
    }

    /// Record audio chunk with minimal latency
    fn record_chunk(&self, py: Python) -> PyResult<Py<PyArray1<f32>>> {
        self.ensure_input_stream()?;

        let shared_buffer = Arc::clone(&self.buffer);
        let chunk_size = self.chunk_size;

        let samples = py.allow_threads(move || -> Result<Vec<f32>, PyErr> {
            let deadline = Instant::now() + Duration::from_millis(200);
            let mut collected = Vec::with_capacity(chunk_size);

            loop {
                {
                    let mut buffer = shared_buffer.lock().unwrap();
                    while let Some(sample) = buffer.pop_front() {
                        collected.push(sample);
                        if collected.len() >= chunk_size {
                            break;
                        }
                    }
                }

                if collected.len() >= chunk_size {
                    break;
                }

                if Instant::now() >= deadline {
                    break;
                }

                std::thread::sleep(Duration::from_millis(5));
            }

            if collected.len() < chunk_size {
                collected.resize(chunk_size, 0.0);
            }

            Ok(collected)
        })?;

        let array = samples.into_pyarray(py);
        Ok(array.to_owned())
    }

    /// Fast VAD preprocessing
    fn preprocess_for_vad(&self, audio: &PyArray1<f32>, py: Python) -> PyResult<Py<PyArray1<f32>>> {
        let audio_ro = audio.readonly();
        let audio_slice = audio_ro.as_slice()?;

        // Apply high-pass filter to remove low-frequency noise
        let filtered: Vec<f32> = audio_slice
            .windows(2) // CHECK: REVERT TO 3
            .map(|window| {
                // Simple high-pass filter: y[n] = x[n] - 0.95 * x[n-1]
                if window.len() >= 2 {
                    window[1] - 0.95 * window[0]
                } else {
                    window[0]
                }
            })
            .collect();

        // Normalize audio
        let max_val = filtered.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
        let normalized: Vec<f32> = if max_val > 0.0 {
            filtered.iter().map(|&x| x / max_val).collect()
        } else {
            filtered
        };

        Ok(normalized.into_pyarray(py).to_owned())
    }

    /// Fast audio playback with minimal latency
    fn play_audio(&self, audio: &PyArray1<f32>, sample_rate: Option<usize>) -> PyResult<()> {
        let audio_ro = audio.readonly();
        let audio_slice = audio_ro.as_slice()?;

        if audio_slice.is_empty() {
            return Ok(());
        }

        let input_rate = sample_rate.unwrap_or(self.sample_rate);
        if input_rate == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Sample rate must be greater than zero",
            ));
        }

        let (output_rate, output_channels) = self.ensure_output_stream()?;

        let resampled: Vec<f32> = if input_rate != output_rate {
            resample_audio(audio_slice, input_rate, output_rate)
        } else {
            audio_slice.to_vec()
        };

        let playback_samples: Vec<f32> = if output_channels <= 1 {
            resampled
        } else {
            interleave_channels(&resampled, output_channels)
        };

        {
            let mut queue = self.playback_buffer.lock().unwrap();
            queue.clear();
            queue.extend(playback_samples);
        }

        self.playback_active.store(true, Ordering::SeqCst);
        let _current_id = self.playback_id.fetch_add(1, Ordering::SeqCst) + 1;

        let guard = self.output_stream.lock().unwrap();
        if let Some(stream) = guard.as_ref() {
            stream.play().map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("Play error: {}", e))
            })?;
        }
        drop(guard);

        Ok(())
    }
}

impl AudioBuffer {
    fn ensure_input_stream(&self) -> PyResult<()> {
        let mut guard = self.input_stream.lock().unwrap();
        if guard.is_some() {
            return Ok(());
        }

        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("No input device"))?;

        let supported_config = device.default_input_config().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("Config error: {}", e))
        })?;
        let sample_format = supported_config.sample_format();
        let config = supported_config.config();
        let input_rate = config.sample_rate.0 as usize;
        let channels = config.channels as usize;
        if channels == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Input device reported zero channels",
            ));
        }
        let target_rate = self.sample_rate;

        let buffer = Arc::clone(&self.buffer);
        let max_buffer_len = self.max_buffer_len;

        let stream = match sample_format {
            SampleFormat::F32 => {
                let buffer = Arc::clone(&buffer);
                device.build_input_stream(
                    &config,
                    move |data: &[f32], _: &cpal::InputCallbackInfo| {
                        handle_input_samples(
                            &buffer,
                            data,
                            input_rate,
                            target_rate,
                            channels,
                            max_buffer_len,
                        );
                    },
                    |err| eprintln!("Audio stream error: {}", err),
                    None,
                )
            }
            SampleFormat::I16 => {
                let buffer = Arc::clone(&buffer);
                device.build_input_stream(
                    &config,
                    move |data: &[i16], _: &cpal::InputCallbackInfo| {
                        let float_samples: Vec<f32> = data
                            .iter()
                            .map(|&sample| sample as f32 / i16::MAX as f32)
                            .collect();
                        handle_input_samples(
                            &buffer,
                            &float_samples,
                            input_rate,
                            target_rate,
                            channels,
                            max_buffer_len,
                        );
                    },
                    |err| eprintln!("Audio stream error: {}", err),
                    None,
                )
            }
            SampleFormat::U16 => {
                let buffer = Arc::clone(&buffer);
                device.build_input_stream(
                    &config,
                    move |data: &[u16], _: &cpal::InputCallbackInfo| {
                        let float_samples: Vec<f32> = data
                            .iter()
                            .map(|&sample| ((sample as f32 / u16::MAX as f32) * 2.0) - 1.0)
                            .collect();
                        handle_input_samples(
                            &buffer,
                            &float_samples,
                            input_rate,
                            target_rate,
                            channels,
                            max_buffer_len,
                        );
                    },
                    |err| eprintln!("Audio stream error: {}", err),
                    None,
                )
            }
            other => {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Unsupported input sample format: {:?}",
                    other
                )));
            }
        }
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Stream error: {}", e)))?;

        stream
            .play()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Play error: {}", e)))?;

        *guard = Some(stream);
        Ok(())
    }

    fn ensure_output_stream(&self) -> PyResult<(usize, usize)> {
        {
            let guard = self.output_stream.lock().unwrap();
            if guard.is_some() {
                let rate = self.output_sample_rate.load(Ordering::SeqCst);
                let channels = self.output_channels.load(Ordering::SeqCst).max(1);
                return Ok((rate, channels));
            }
        }

        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("No output device"))?;

        let supported_config = device.default_output_config().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("Config error: {}", e))
        })?;

        let sample_format = supported_config.sample_format();
        let config = supported_config.config();
        let output_rate = config.sample_rate.0 as usize;
        let channels = config.channels as usize;

        if channels == 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Output device reported zero channels",
            ));
        }

        self.output_sample_rate.store(output_rate, Ordering::SeqCst);
        self.output_channels
            .store(channels.max(1), Ordering::SeqCst);

        let stream = match sample_format {
            SampleFormat::F32 => {
                let playback_buffer = Arc::clone(&self.playback_buffer);
                let playback_active = Arc::clone(&self.playback_active);
                let playback_id = Arc::clone(&self.playback_id);
                device.build_output_stream(
                    &config,
                    move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                        write_output_buffer_f32(
                            data,
                            &playback_buffer,
                            &playback_active,
                            &playback_id,
                        );
                    },
                    |err| eprintln!("Audio output error: {}", err),
                    None,
                )
            }
            SampleFormat::I16 => {
                let playback_buffer = Arc::clone(&self.playback_buffer);
                let playback_active = Arc::clone(&self.playback_active);
                let playback_id = Arc::clone(&self.playback_id);
                device.build_output_stream(
                    &config,
                    move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                        write_output_buffer_i16(
                            data,
                            &playback_buffer,
                            &playback_active,
                            &playback_id,
                        );
                    },
                    |err| eprintln!("Audio output error: {}", err),
                    None,
                )
            }
            SampleFormat::U16 => {
                let playback_buffer = Arc::clone(&self.playback_buffer);
                let playback_active = Arc::clone(&self.playback_active);
                let playback_id = Arc::clone(&self.playback_id);
                device.build_output_stream(
                    &config,
                    move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                        write_output_buffer_u16(
                            data,
                            &playback_buffer,
                            &playback_active,
                            &playback_id,
                        );
                    },
                    |err| eprintln!("Audio output error: {}", err),
                    None,
                )
            }
            other => {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "Unsupported output sample format: {:?}",
                    other
                )));
            }
        }
        .map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("Output stream error: {}", e))
        })?;

        stream
            .play()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Play error: {}", e)))?;

        let mut guard = self.output_stream.lock().unwrap();
        *guard = Some(stream);

        Ok((output_rate, channels.max(1)))
    }
}

fn resample_audio(input: &[f32], input_rate: usize, output_rate: usize) -> Vec<f32> {
    if input_rate == 0 || output_rate == 0 || input.is_empty() || input_rate == output_rate {
        return input.to_vec();
    }

    let ratio = output_rate as f32 / input_rate as f32;
    let output_len = ((input.len() as f32) * ratio).round().max(1.0) as usize;

    let mut output = Vec::with_capacity(output_len);
    for n in 0..output_len {
        let position = n as f32 / ratio;
        let index = position.floor() as usize;
        let frac = position - index as f32;
        if index + 1 < input.len() {
            let start = input[index];
            let end = input[index + 1];
            output.push(start + (end - start) * frac);
        } else {
            output.push(*input.last().unwrap_or(&0.0));
        }
    }

    output
}

fn interleave_channels(samples: &[f32], channels: usize) -> Vec<f32> {
    let mut interleaved = Vec::with_capacity(samples.len() * channels);
    for &sample in samples {
        for _ in 0..channels {
            interleaved.push(sample);
        }
    }
    interleaved
}

fn handle_input_samples(
    buffer: &Arc<Mutex<VecDeque<f32>>>,
    data: &[f32],
    input_rate: usize,
    target_rate: usize,
    channels: usize,
    max_buffer_len: usize,
) {
    if data.is_empty() || channels == 0 {
        return;
    }

    let source: Cow<[f32]> = if channels <= 1 {
        Cow::Borrowed(data)
    } else {
        Cow::Owned(mix_down_to_mono(data, channels))
    };

    let processed: Cow<[f32]> = if input_rate == target_rate {
        Cow::Borrowed(source.as_ref())
    } else {
        Cow::Owned(resample_audio(source.as_ref(), input_rate, target_rate))
    };

    if processed.is_empty() {
        return;
    }

    let mut buffer = buffer.lock().unwrap();
    for &sample in processed.iter() {
        buffer.push_back(sample);
        if buffer.len() > max_buffer_len {
            buffer.pop_front();
        }
    }
}

fn mix_down_to_mono(data: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data.to_vec();
    }

    let frame_count = data.len() / channels;
    let mut mono = Vec::with_capacity(frame_count);
    for frame in data.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / channels as f32);
    }

    let remainder = data.len() % channels;
    if remainder != 0 {
        let mut sum = 0.0f32;
        for sample in &data[data.len() - remainder..] {
            sum += *sample;
        }
        mono.push(sum / remainder as f32);
    }

    mono
}

fn write_output_buffer_f32(
    data: &mut [f32],
    playback_buffer: &Arc<Mutex<VecDeque<f32>>>,
    playback_active: &Arc<AtomicBool>,
    playback_id: &Arc<AtomicUsize>,
) {
    let mut buffer = playback_buffer.lock().unwrap();
    for sample in data.iter_mut() {
        *sample = buffer.pop_front().unwrap_or(0.0);
    }
    let empty = buffer.is_empty();
    drop(buffer);

    if empty {
        playback_active.store(false, Ordering::SeqCst);
        playback_id.fetch_add(1, Ordering::SeqCst);
    }
}

fn write_output_buffer_i16(
    data: &mut [i16],
    playback_buffer: &Arc<Mutex<VecDeque<f32>>>,
    playback_active: &Arc<AtomicBool>,
    playback_id: &Arc<AtomicUsize>,
) {
    let mut buffer = playback_buffer.lock().unwrap();
    for sample in data.iter_mut() {
        let value = buffer.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
        *sample = (value * i16::MAX as f32).round() as i16;
    }
    let empty = buffer.is_empty();
    drop(buffer);

    if empty {
        playback_active.store(false, Ordering::SeqCst);
        playback_id.fetch_add(1, Ordering::SeqCst);
    }
}

fn write_output_buffer_u16(
    data: &mut [u16],
    playback_buffer: &Arc<Mutex<VecDeque<f32>>>,
    playback_active: &Arc<AtomicBool>,
    playback_id: &Arc<AtomicUsize>,
) {
    let mut buffer = playback_buffer.lock().unwrap();
    for sample in data.iter_mut() {
        let value = buffer.pop_front().unwrap_or(0.0).clamp(-1.0, 1.0);
        let scaled = (value * 0.5 + 0.5) * u16::MAX as f32;
        *sample = scaled.round() as u16;
    }
    let empty = buffer.is_empty();
    drop(buffer);

    if empty {
        playback_active.store(false, Ordering::SeqCst);
        playback_id.fetch_add(1, Ordering::SeqCst);
    }
}

/// Fast HTTP client for Ollama communication
#[pyclass(unsendable)]
struct FastHttpClient {
    client: reqwest::Client,
    runtime: Runtime,
}

#[pymethods]
impl FastHttpClient {
    #[new]
    fn new() -> Self {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .expect("Failed to create HTTP client");

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("Failed to build Tokio runtime");

        Self { client, runtime }
    }

    /// Fast Ollama query with connection pooling
    fn query_ollama(&self, model: String, prompt: String, py: Python) -> PyResult<String> {
        let response = py.allow_threads(|| {
            self.runtime.block_on(async {
                let payload = serde_json::json!({
                    "model": model,
                    "prompt": prompt,
                    "stream": false,
                    "options": {
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "max_tokens": 150
                    }
                });

                self.client
                    .post("http://localhost:11434/api/generate")
                    .json(&payload)
                    .send()
                    .await?
                    .json::<serde_json::Value>()
                    .await
            })
        });

        match response {
            Ok(json) => {
                let reply = json["response"].as_str().unwrap_or("").to_string();
                Ok(reply)
            }
            Err(e) => Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Request failed: {}",
                e
            ))),
        }
    }
}

/// Python module
#[pymodule]
fn audio_processor(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<AudioBuffer>()?;
    m.add_class::<FastHttpClient>()?;
    Ok(())
}
