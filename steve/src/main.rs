// Steve's ears on tinyasr: hears the microphone and prints each phrase in
// whisper-stream's lines ("[Start speaking]", "### Transcription N START |
// t0 = .. ms | t1 = .. ms", one timed segment, "### Transcription N END"), so
// Steve reads it as he reads whisper-stream.
//
//   tinyasr-stream -m <model.tzf> -vm <silero_vad.onnx> [-c <mic>] [-t <threads>] [-l <lang>] [-hints "a|b"]
//   tinyasr-stream -m .. -vm .. -f <clip.wav>      print one clip's text and stop
//   tinyasr-stream -m .. -vm .. --play <clip.wav>  a clip as if heard live, for tests
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tinyasr::{Event, Models, Options, Session, Word};

const RATE: usize = 16_000;

#[repr(C)]
struct AudioSpec {
    freq: c_int,
    format: u16,
    channels: u8,
    silence: u8,
    samples: u16,
    padding: u16,
    size: u32,
    callback: Option<extern "C" fn(*mut c_void, *mut u8, c_int)>,
    userdata: *mut c_void,
}

#[cfg_attr(windows, link(name = "SDL2", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "SDL2"))]
unsafe extern "C" {
    fn SDL_Init(flags: u32) -> c_int;
    fn SDL_GetError() -> *const c_char;
    fn SDL_GetNumAudioDevices(iscapture: c_int) -> c_int;
    fn SDL_GetAudioDeviceName(index: c_int, iscapture: c_int) -> *const c_char;
    fn SDL_OpenAudioDevice(device: *const c_char, iscapture: c_int, desired: *const AudioSpec, obtained: *mut AudioSpec, allowed_changes: c_int) -> u32;
    fn SDL_PauseAudioDevice(dev: u32, pause_on: c_int);
    fn SDL_DequeueAudio(dev: u32, data: *mut c_void, len: u32) -> u32;
}

const SDL_INIT_AUDIO: u32 = 0x10;
const AUDIO_F32: u16 = 0x8120;

fn sdl_error() -> String {
    unsafe { CStr::from_ptr(SDL_GetError()).to_string_lossy().into_owned() }
}

struct Args {
    model: String,
    vad: String,
    mic: Option<i32>,
    threads: usize,
    lang: String,
    file: Option<String>,
    play: Option<String>,
    hints: Vec<String>,
}

fn args() -> Result<Args, String> {
    let mut a = Args { model: String::new(), vad: String::new(), mic: None, threads: 2, lang: "en".into(), file: None, play: None, hints: Vec::new() };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or(format!("{k} needs a value"));
        match k.as_str() {
            "-m" => a.model = v()?,
            "-vm" => a.vad = v()?,
            "-c" => a.mic = Some(v()?.parse().map_err(|_| "-c takes a number")?),
            "-t" => a.threads = v()?.parse().map_err(|_| "-t takes a number")?,
            "-l" => a.lang = v()?,
            "-f" => a.file = Some(v()?),
            "--play" => a.play = Some(v()?),
            "-hints" => a.hints = v()?.split('|').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect(),
            _ => return Err(format!("unknown option {k}")),
        }
    }
    Ok(a)
}

/// 16 kHz mono 16-bit PCM from a WAV file.
fn wav(path: &str) -> Result<Vec<f32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(format!("{path}: not a WAV file"));
    }
    let mut i = 12;
    let mut fmt_ok = false;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let n = u32::from_le_bytes([b[i + 4], b[i + 5], b[i + 6], b[i + 7]]) as usize;
        let body = &b[i + 8..(i + 8 + n).min(b.len())];
        if id == b"fmt " && body.len() >= 16 {
            let ch = u16::from_le_bytes([body[2], body[3]]);
            let sr = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let bits = u16::from_le_bytes([body[14], body[15]]);
            fmt_ok = ch == 1 && sr as usize == RATE && bits == 16;
        }
        if id == b"data" {
            if !fmt_ok {
                return Err(format!("{path}: needs 16 kHz mono 16-bit"));
            }
            return Ok(body.chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0).collect());
        }
        i += 8 + n + (n & 1);
    }
    Err(format!("{path}: no audio"))
}

fn stamp(ms: i64) -> String {
    let ms = ms.max(0);
    format!("{:02}:{:02}:{:02}.{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

fn text(ws: &[Word]) -> String {
    let s: String = ws.iter().map(|w| if w.join { w.text.clone() } else { format!(" {}", w.text) }).collect();
    s.trim().to_string()
}

/// Gathers finished sentences and prints them as one transcription once
/// nothing more is being said, as whisper-stream prints one per pause.
struct Out {
    n: u32,
    done: Vec<Word>,
    busy: bool,
    keep: Option<Vec<Word>>, // gathered here instead of printed
}

impl Out {
    fn take(&mut self, events: Vec<Event>) {
        for e in events {
            match e {
                Event::Commit(ws) => self.done.extend(ws),
                Event::Partial { open, tail } => self.busy = !open.is_empty() || !tail.is_empty(),
                _ => {}
            }
        }
        if !self.busy {
            self.flush();
        }
    }

    fn flush(&mut self) {
        let t = text(&self.done);
        if t.is_empty() {
            self.done.clear();
            return;
        }
        if let Some(k) = &mut self.keep {
            k.append(&mut self.done);
            self.n += 1;
            return;
        }
        let t0 = (self.done[0].start * 1000.0) as i64;
        let t1 = ((self.done[self.done.len() - 1].end * 1000.0) as i64).max(t0);
        let mut o = std::io::stdout().lock();
        let _ = writeln!(o, "### Transcription {} START | t0 = {t0} ms | t1 = {t1} ms", self.n);
        let _ = writeln!(o, "[{} --> {}]  {t}", stamp(0), stamp(t1 - t0));
        let _ = writeln!(o, "### Transcription {} END", self.n);
        let _ = o.flush();
        self.n += 1;
        self.done.clear();
    }
}

fn session<'m>(m: &'m Models, a: &Args, clock: Box<dyn Fn() -> f64>) -> Result<Session<'m>, String> {
    let mut s = Session::new(m, &a.lang, Options { clock: Some(clock), ..Default::default() })?;
    if !a.hints.is_empty() {
        s.set_context_phrases(&a.hints.iter().map(String::as_str).collect::<Vec<_>>(), 0.0);
    }
    Ok(s)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tinyasr-stream: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let a = args()?;
    if a.file.is_none() && a.play.is_none() {
        // the microphones first, before the model: Steve numbers them by a run with no model
        if unsafe { SDL_Init(SDL_INIT_AUDIO) } != 0 {
            return Err(format!("cannot start SDL audio: {}", sdl_error()));
        }
        for i in 0..unsafe { SDL_GetNumAudioDevices(1) } {
            let name = unsafe { CStr::from_ptr(SDL_GetAudioDeviceName(i, 1)) }.to_string_lossy().into_owned();
            eprintln!("init: - Capture device #{i}: '{name}'");
        }
    }
    let mut m = Models::load_file(&a.model, &a.vad).map_err(|e| format!("{}: {e}", a.model))?;
    m.set_threads(a.threads);

    // a recording is heard as live, through the same session, on a clock of
    // the audio fed: -f gives only its words (Steve's eval), --play its lines
    if let Some(f) = a.file.as_ref().or(a.play.as_ref()) {
        let mut out = Out { n: 0, done: Vec::new(), busy: false, keep: a.file.is_some().then(Vec::new) };
        // quiet around it, as a speaker starts and stops
        let mut audio = vec![0.0; RATE / 2];
        audio.extend(wav(f)?);
        audio.extend([0.0; RATE]);
        let heard = Arc::new(AtomicU64::new(0));
        let h = heard.clone();
        let mut s = session(&m, &a, Box::new(move || h.load(Ordering::Relaxed) as f64 / RATE as f64))?;
        if out.keep.is_none() {
            println!("[Start speaking]");
        }
        for chunk in audio.chunks(RATE / 50) {
            heard.fetch_add(chunk.len() as u64, Ordering::Relaxed);
            let n = out.n;
            out.take(s.push(chunk));
            if out.n != n && out.keep.is_none() {
                eprintln!("printed at {:.2} s of audio", heard.load(Ordering::Relaxed) as f64 / RATE as f64);
            }
        }
        out.take(s.finish());
        out.flush();
        if let Some(ws) = out.keep {
            println!("{}", text(&ws));
        }
        return Ok(());
    }

    let mut out = Out { n: 0, done: Vec::new(), busy: false, keep: None };

    let name = match a.mic {
        Some(i) => unsafe { SDL_GetAudioDeviceName(i, 1) },
        None => std::ptr::null(),
    };
    let name = if name.is_null() { None } else { Some(CString::from(unsafe { CStr::from_ptr(name) })) };
    let want = AudioSpec { freq: RATE as c_int, format: AUDIO_F32, channels: 1, silence: 0, samples: 1024, padding: 0, size: 0, callback: None, userdata: std::ptr::null_mut() };
    let mut have = AudioSpec { freq: 0, format: 0, channels: 0, silence: 0, samples: 0, padding: 0, size: 0, callback: None, userdata: std::ptr::null_mut() };
    let dev = unsafe { SDL_OpenAudioDevice(name.as_ref().map_or(std::ptr::null(), |n| n.as_ptr()), 1, &want, &mut have, 0) };
    if dev == 0 {
        return Err(format!("cannot open the microphone: {}", sdl_error()));
    }
    unsafe { SDL_PauseAudioDevice(dev, 0) };
    let start = Instant::now();
    let mut s = session(&m, &a, Box::new(move || start.elapsed().as_secs_f64()))?;
    println!("[Start speaking]");
    let _ = std::io::stdout().flush();
    let mut buf = vec![0f32; RATE / 10];
    loop {
        let got = unsafe { SDL_DequeueAudio(dev, buf.as_mut_ptr() as *mut c_void, (buf.len() * 4) as u32) } as usize / 4;
        if got == 0 {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        }
        out.take(s.push(&buf[..got]));
    }
}
