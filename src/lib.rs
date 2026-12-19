//! # `seal-runtime`
//!
//! Public, zero-secret Rust runtime SDK for loading and executing tamper-resistant
//! `.seal` AI model binaries produced by [Tamper Proof AI](https://tamperproof.io).
//!
//! This crate contains **zero** compiler code, **zero** model transform parameters, and **zero**
//! private signing keys. It provides safe, idiomatic RAII bindings over the public native runtime
//! shared library (`libmodelshield.dylib` / `libmodelshield.so`) as well as a standalone
//! [`SealCliRunner`] wrapper for self-contained `seal_cli` executables.
//!
//! ## Quick Start
//!
//! ```no_run
//! use seal_runtime::{Accel, SealModel};
//!
//! # fn main() -> Result<(), seal_runtime::SealError> {
//! let mut model = SealModel::builder("./tinyllm_demo.seal")
//!     .accel(Accel::Auto)
//!     .open()?;
//!
//! let out = model.generate(&[1, 5, 9, 13], 8, 5)?;
//! println!("generated token IDs: {:?}", out.tokens);
//!
//! let tel = model.telemetry()?;
//! println!("tamper_flags={} distill_tripped={}", tel.tamper_flags, tel.distill_tripped);
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod error;
mod ffi;
mod types;

pub use crate::error::{Result, SealError};
pub use crate::types::{
    Accel, CliOutput, GenerateOutput, ModelKind, PoolMode, QuantMode, Telemetry, TopLogit,
};

use crate::ffi::RuntimeLib;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

/// Configuration builder for opening a compiled `.seal` model binary.
#[derive(Debug, Clone)]
pub struct SealOpenBuilder {
    seal_path: PathBuf,
    ticket: Option<String>,
    accel: Accel,
    lib_path: Option<PathBuf>,
}

impl SealOpenBuilder {
    /// Creates a new builder targeting the given `.seal` artifact path.
    pub fn new(seal_path: impl AsRef<Path>) -> Self {
        Self {
            seal_path: seal_path.as_ref().to_path_buf(),
            ticket: None,
            accel: Accel::Auto,
            lib_path: None,
        }
    }

    /// Attaches an optional host-bound hex deployment ticket (`0x...`).
    ///
    /// Self-contained `.seal` demos and sealed artifacts do not require a ticket.
    pub fn ticket(mut self, ticket: impl Into<String>) -> Self {
        self.ticket = Some(ticket.into());
        self
    }

    /// Selects the preferred hardware accelerator backend (`Auto`, `Cpu`, `Metal`, or `Cuda`).
    pub fn accel(mut self, accel: Accel) -> Self {
        self.accel = accel;
        self
    }

    /// Overrides discovery of the native runtime shared library (`libmodelshield.so` / `.dylib`).
    pub fn library_path(mut self, path: impl AsRef<Path>) -> Self {
        self.lib_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Opens the `.seal` binary using the resolved native runtime library.
    pub fn open(self) -> Result<SealModel> {
        SealModel::open_with_builder(self)
    }
}

/// Safe RAII handle to an initialized `.seal` runtime instance.
///
/// Dropping [`SealModel`] automatically zeroes runtime state and releases native buffers via
/// `ms_close`.
pub struct SealModel {
    lib: Arc<RuntimeLib>,
    ctx: *mut ffi::MsCtx,
}

// Native ms_ctx protects mutable distillation/runtime state internally.
unsafe impl Send for SealModel {}

impl SealModel {
    /// Returns a configurable [`SealOpenBuilder`] for `seal_path`.
    pub fn builder(seal_path: impl AsRef<Path>) -> SealOpenBuilder {
        SealOpenBuilder::new(seal_path)
    }

    /// Opens a `.seal` model with default accelerator selection (`Accel::Auto`).
    pub fn open(seal_path: impl AsRef<Path>) -> Result<Self> {
        Self::builder(seal_path).open()
    }

    fn open_with_builder(cfg: SealOpenBuilder) -> Result<Self> {
        if !cfg.seal_path.exists() {
            return Err(SealError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("seal file not found: {}", cfg.seal_path.display()),
            )));
        }
        let lib = Arc::new(RuntimeLib::load(cfg.lib_path.as_deref())?);
        let c_path = to_cstring(cfg.seal_path.to_string_lossy().as_ref())?;
        let c_ticket = match cfg.ticket {
            Some(ref t) if !t.is_empty() => Some(to_cstring(t)?),
            _ => None,
        };
        let mut ctx: *mut ffi::MsCtx = std::ptr::null_mut();
        let rc = unsafe {
            (lib.ms_open)(
                c_path.as_ptr(),
                c_ticket.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                cfg.accel as i32,
                &mut ctx,
            )
        };
        if rc != 0 || ctx.is_null() {
            return Err(SealError::RuntimeStatus {
                op: "ms_open",
                code: rc,
            });
        }
        Ok(Self { lib, ctx })
    }

    /// Runs autoregressive next-token generation on a `.seal` language model.
    pub fn generate(
        &mut self,
        prompt_ids: &[i32],
        steps: usize,
        top_k: usize,
    ) -> Result<GenerateOutput> {
        if prompt_ids.is_empty() || steps == 0 {
            return Err(SealError::InvalidArgument(
                "prompt_ids and steps must be non-empty",
            ));
        }
        let mut out_ids = vec![0i32; steps];
        let mut top_buf = vec![TopLogit::default(); top_k];
        let top_ptr = if top_k > 0 {
            top_buf.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let rc = unsafe {
            (self.lib.ms_generate)(
                self.ctx,
                prompt_ids.as_ptr(),
                prompt_ids.len() as i32,
                steps as i32,
                out_ids.as_mut_ptr(),
                top_ptr,
                top_k as i32,
            )
        };
        if rc != 0 {
            return Err(SealError::RuntimeStatus {
                op: "ms_generate",
                code: rc,
            });
        }
        Ok(GenerateOutput {
            next_token: out_ids[0],
            tokens: out_ids,
            top_logits: top_buf,
        })
    }

    /// Runs bidirectional encoder inference (e.g., BERT / MiniLM) and returns a dense vector.
    pub fn encode(
        &mut self,
        token_ids: &[i32],
        pool_mode: PoolMode,
        out_dim: usize,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() || out_dim == 0 {
            return Err(SealError::InvalidArgument(
                "token_ids and out_dim must be non-empty",
            ));
        }
        let mut out = vec![0.0f32; out_dim];
        let rc = unsafe {
            (self.lib.ms_encode)(
                self.ctx,
                token_ids.as_ptr(),
                token_ids.len() as i32,
                pool_mode.as_c_int(),
                out.as_mut_ptr(),
                out_dim as i32,
            )
        };
        if rc != 0 {
            return Err(SealError::RuntimeStatus {
                op: "ms_encode",
                code: rc,
            });
        }
        Ok(out)
    }

    /// Executes continuous vector inference (e.g., ONNX classifiers, RL graders, MLP heads).
    pub fn forward_vec(&mut self, inputs: &[f32], out_dim: usize) -> Result<Vec<f32>> {
        if inputs.is_empty() || out_dim == 0 {
            return Err(SealError::InvalidArgument(
                "inputs and out_dim must be non-empty",
            ));
        }
        let mut out = vec![0.0f32; out_dim];
        let rc = unsafe {
            (self.lib.ms_forward_vec)(
                self.ctx,
                inputs.as_ptr(),
                inputs.len() as i32,
                out.as_mut_ptr(),
                out_dim as i32,
            )
        };
        if rc != 0 {
            return Err(SealError::RuntimeStatus {
                op: "ms_forward_vec",
                code: rc,
            });
        }
        Ok(out)
    }

    /// Executes universal compiled graph inference accepting discrete tokens and/or tensors.
    pub fn forward_graph(
        &mut self,
        tokens: Option<&[i32]>,
        inputs: Option<&[f32]>,
        out_dim: usize,
    ) -> Result<Vec<f32>> {
        if out_dim == 0 {
            return Err(SealError::InvalidArgument("out_dim must be positive"));
        }
        let (tok_ptr, tok_len) = match tokens {
            Some(t) if !t.is_empty() => (t.as_ptr(), t.len() as i32),
            _ => (std::ptr::null(), 0),
        };
        let (in_ptr, in_len) = match inputs {
            Some(v) if !v.is_empty() => (v.as_ptr(), v.len() as i32),
            _ => (std::ptr::null(), 0),
        };
        let mut out = vec![0.0f32; out_dim];
        let rc = unsafe {
            (self.lib.ms_forward_graph)(
                self.ctx,
                tok_ptr,
                tok_len,
                in_ptr,
                in_len,
                out.as_mut_ptr(),
                out_dim as i32,
            )
        };
        if rc != 0 {
            return Err(SealError::RuntimeStatus {
                op: "ms_forward_graph",
                code: rc,
            });
        }
        Ok(out)
    }

    /// Reads runtime telemetry counters, active backend, tamper flags, and distillation score.
    pub fn telemetry(&self) -> Result<Telemetry> {
        let mut raw = types::RawTelemetry::default();
        let rc = unsafe { (self.lib.ms_get_telemetry)(self.ctx, &mut raw) };
        if rc != 0 {
            return Err(SealError::RuntimeStatus {
                op: "ms_get_telemetry",
                code: rc,
            });
        }
        Ok(Telemetry::from_raw(raw))
    }

    /// Requests a cryptographically signed (Ed25519 + HMAC-SHA256) audit receipt JSON string.
    pub fn receipt_json(&mut self, rollout_id: u64) -> Result<String> {
        let mut buf = vec![0u8; 4096];
        let rc = unsafe {
            (self.lib.ms_get_receipt)(self.ctx, rollout_id, buf.as_mut_ptr().cast(), buf.len())
        };
        if rc != 0 {
            return Err(SealError::RuntimeStatus {
                op: "ms_get_receipt",
                code: rc,
            });
        }
        let cstr = CStr::from_bytes_until_nul(&buf)
            .map_err(|_| SealError::InvalidArgument("malformed receipt string"))?;
        Ok(cstr.to_string_lossy().into_owned())
    }

    /// Applies a signed Ed25519 lease/revocation JSON payload to this runtime context.
    pub fn apply_lease_json(&mut self, lease_json: &str) -> Result<()> {
        let c_json = to_cstring(lease_json)?;
        let rc = unsafe { (self.lib.ms_apply_lease_json)(self.ctx, c_json.as_ptr()) };
        if rc != 0 {
            return Err(SealError::RuntimeStatus {
                op: "ms_apply_lease_json",
                code: rc,
            });
        }
        Ok(())
    }

    /// Sets an optional cumulative query cap (`0` disables the limit).
    pub fn set_query_budget(&mut self, max_queries: u64) -> Result<()> {
        let rc = unsafe { (self.lib.ms_set_query_budget)(self.ctx, max_queries) };
        if rc != 0 {
            return Err(SealError::RuntimeStatus {
                op: "ms_set_query_budget",
                code: rc,
            });
        }
        Ok(())
    }
}

impl Drop for SealModel {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self.lib.ms_close)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

/// Self-contained subprocess wrapper for running `.seal` artifacts via `seal_cli`.
#[derive(Debug, Clone)]
pub struct SealCliRunner {
    cli_path: PathBuf,
}

impl SealCliRunner {
    /// Creates a CLI runner backed by the specified `seal_cli` binary path.
    pub fn new(cli_path: impl AsRef<Path>) -> Result<Self> {
        let p = cli_path.as_ref().to_path_buf();
        if !p.exists() {
            return Err(SealError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("seal_cli binary not found: {}", p.display()),
            )));
        }
        Ok(Self { cli_path: p })
    }

    /// Executes inference with a natural-language prompt and decodes output tokens using `vocab.json` if present.
    pub fn run_prompt(
        &self,
        seal_file: impl AsRef<Path>,
        prompt: &str,
        steps: usize,
        accel: Accel,
    ) -> Result<CliOutput> {
        let seal_p = seal_file.as_ref();
        let out = Command::new(&self.cli_path)
            .arg("--seal-file")
            .arg(seal_p)
            .arg("--prompt")
            .arg(prompt)
            .arg("--steps")
            .arg(steps.to_string())
            .arg("--accel")
            .arg(accel.as_str())
            .output()?;
        if !out.status.success() {
            return Err(SealError::ProcessFailed {
                status: out.status.code().unwrap_or(-1),
                stderr: String::from_utf8_lossy(&out.stderr).trim().to_string(),
            });
        }
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let parsed = parse_cli_json(&stdout, seal_p.with_file_name("vocab.json").as_path());
        Ok(parsed)
    }
}

/// Deterministically tokenizes a prompt into integer IDs using FNV-1a word hashing (`mod vocab_size`),
/// optionally preferring exact lowercase matches from a vocabulary map.
pub fn encode_prompt_tokens(
    prompt: &str,
    vocab: Option<&HashMap<String, i32>>,
    vocab_size: usize,
) -> Vec<i32> {
    let mod_v = vocab_size.max(16) as u32;
    let mut ids = Vec::new();
    for raw in prompt.split_whitespace() {
        let w = raw
            .trim_matches(|c: char| ".,!?;:\"'()[]{}".contains(c))
            .to_lowercase();
        if w.is_empty() {
            continue;
        }
        if let Some(v) = vocab.and_then(|m| m.get(&w)) {
            ids.push(*v);
        } else {
            let mut h: u32 = 2_166_136_261;
            for b in w.as_bytes() {
                h ^= u32::from(*b);
                h = h.wrapping_mul(16_777_619);
            }
            ids.push((h % mod_v) as i32);
        }
    }
    if ids.is_empty() {
        vec![1, 5, 9, 13]
    } else {
        ids
    }
}

fn parse_cli_json(raw: &str, vocab_path: &Path) -> CliOutput {
    let mut next_token = None;
    let mut generated = Vec::new();
    if let Some(nt_pos) = raw.find("\"next_token\":") {
        let rest = &raw[nt_pos + "\"next_token\":".len()..];
        let num_str: String = rest
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '-')
            .collect();
        next_token = num_str.parse::<i32>().ok();
    }
    if let Some(g_pos) = raw.find("\"generated\":[") {
        let rest = &raw[g_pos + "\"generated\":[".len()..];
        if let Some(end) = rest.find(']') {
            for item in rest[..end].split(',') {
                if let Ok(v) = item.trim().parse::<i32>() {
                    generated.push(v);
                }
            }
        }
    }
    let decoded_text = load_vocab_text(vocab_path, &generated);
    CliOutput {
        raw_json: raw.to_string(),
        next_token,
        generated,
        decoded_text,
    }
}

fn load_vocab_text(vocab_path: &Path, ids: &[i32]) -> Option<String> {
    if ids.is_empty() || !vocab_path.exists() {
        return None;
    }
    let txt = std::fs::read_to_string(vocab_path).ok()?;
    let mut id_to_tok = HashMap::new();
    for line in txt.lines() {
        let t = line.trim().trim_end_matches(',');
        if let Some((k, v)) = t.split_once(':') {
            let k_clean = k.trim().trim_matches('"');
            let v_clean = v.trim().trim_matches('"');
            if let Ok(id) = k_clean.parse::<i32>() {
                id_to_tok.insert(id, v_clean.to_string());
            }
        }
    }
    if id_to_tok.is_empty() {
        return None;
    }
    let words: Vec<String> = ids
        .iter()
        .map(|id| {
            id_to_tok
                .get(id)
                .cloned()
                .unwrap_or_else(|| format!("<{id}>"))
        })
        .collect();
    Some(words.join(" "))
}

fn to_cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| SealError::InvalidArgument("string contains interior NUL byte"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn abi_struct_sizes_match_c_header() {
        assert_eq!(size_of::<TopLogit>(), 8);
        assert_eq!(size_of::<types::RawTelemetry>(), 80);
    }

    #[test]
    fn prompt_tokenizer_deterministic_and_non_empty() {
        let t1 = encode_prompt_tokens("Summarize clinical triage note", None, 128);
        let t2 = encode_prompt_tokens("Summarize, clinical! triage note.", None, 128);
        assert_eq!(t1, t2);
        assert_eq!(t1.len(), 4);
        assert!(t1.iter().all(|&x| (0..128).contains(&x)));
        assert_eq!(encode_prompt_tokens("   ", None, 128), vec![1, 5, 9, 13]);
    }

    #[test]
    fn open_missing_seal_returns_not_found() {
        let err = SealModel::open("/nonexistent/missing_demo.seal")
            .err()
            .unwrap();
        assert!(matches!(err, SealError::Io(_)));
    }

    #[test]
    fn parse_cli_json_extracts_generated_ids() {
        let raw = r#"{"next_token":53,"generated":[53,12,63],"top_logits":[]}"#;
        let out = parse_cli_json(raw, Path::new("/nonexistent/vocab.json"));
        assert_eq!(out.next_token, Some(53));
        assert_eq!(out.generated, vec![53, 12, 63]);
        assert!(out.decoded_text.is_none());
    }
}
