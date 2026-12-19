use std::fmt;

/// Hardware accelerator preference for `.seal` runtime execution.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Accel {
    /// Automatically choose the best accelerator available (Metal/CUDA/CPU).
    #[default]
    Auto = 0,
    /// Force SIMD-accelerated host CPU execution.
    Cpu = 1,
    /// Request Apple Metal GPU execution (macOS arm64).
    Metal = 2,
    /// Request NVIDIA CUDA GPU execution (Linux / CUDA hosts).
    Cuda = 3,
}

impl Accel {
    /// Returns the CLI flag string corresponding to this accelerator selection.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
        }
    }
}

/// High-level model family reported by `.seal` telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Legacy GPT-Neo family.
    GptNeo,
    /// Decoder-only LLM (Llama / Qwen / Mistral / Gemma / OpenELM).
    DecoderLlm,
    /// Compiled continuous ONNX / MLP module.
    OnnxContinuous,
    /// Looped Mixture-of-Experts Transformer.
    LoopedMoe,
    /// Mixture-of-Experts / quantized router model.
    ExpertMoe,
    /// Bidirectional embedding / encoder Transformer (BERT / MiniLM).
    Encoder,
    /// Universal compiled graph model (`MS_MODEL_GENERIC`).
    UniversalGraph,
    /// Unrecognized future model identifier.
    Unknown(u32),
}

impl ModelKind {
    fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::GptNeo,
            1 => Self::DecoderLlm,
            2 => Self::OnnxContinuous,
            3 => Self::LoopedMoe,
            4 => Self::ExpertMoe,
            5 => Self::Encoder,
            6 => Self::UniversalGraph,
            other => Self::Unknown(other),
        }
    }
}

/// Parameter quantization mode inside the `.seal` artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    /// High-precision 8/9-bit quantized runtime layout.
    Q8,
    /// Compact 4/8-bit quantized runtime layout.
    Q4,
    /// Unrecognized future quantization ID.
    Unknown(u32),
}

impl QuantMode {
    fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Q8,
            1 => Self::Q4,
            other => Self::Unknown(other),
        }
    }
}

/// Pooling strategy for [`crate::SealModel::encode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolMode {
    /// Use the `[CLS]` token representation (`0`).
    Cls,
    /// Mean-pool hidden states across sequence tokens (`1`).
    Mean,
    /// Use `[CLS]` pooling followed by L2 normalization (`2`).
    ClsNormalized,
    /// Mean-pool across sequence tokens followed by L2 normalization (`3`).
    MeanNormalized,
}

impl PoolMode {
    pub(crate) fn as_c_int(self) -> i32 {
        match self {
            Self::Cls => 0,
            Self::Mean => 1,
            Self::ClsNormalized => 2,
            Self::MeanNormalized => 3,
        }
    }
}

/// Top candidate token ID and logit score returned by [`crate::SealModel::generate`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TopLogit {
    /// Vocabulary token ID.
    pub id: i32,
    /// Unnormalized next-token logit score.
    pub logit: f32,
}

/// Result returned by [`crate::SealModel::generate`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateOutput {
    /// First generated token ID.
    pub next_token: i32,
    /// Full sequence of generated token IDs.
    pub tokens: Vec<i32>,
    /// Optional sorted top-k logits for the first step.
    pub top_logits: Vec<TopLogit>,
}

/// Parsed output returned by [`crate::SealCliRunner::run_prompt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOutput {
    /// Raw JSON line emitted by `seal_cli`.
    pub raw_json: String,
    /// First predicted token ID, if present.
    pub next_token: Option<i32>,
    /// Generated token IDs.
    pub generated: Vec<i32>,
    /// Decoded text string if `vocab.json` was available next to the `.seal` file.
    pub decoded_text: Option<String>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RawTelemetry {
    pub shard_bytes: u64,
    pub transform_bytes: u64,
    pub runtime_arena_bytes: u64,
    pub model_kind: u32,
    pub quant_mode: u32,
    pub hidden_dim: u32,
    pub inter_dim: u32,
    pub num_layers: u32,
    pub vocab_size: u32,
    pub accel_active: u32,
    pub distill_tripped: u32,
    pub tamper_flags: u32,
    pub queries_processed: u64,
    pub distill_score: f64,
}

/// Public runtime telemetry & security posture counters from `.seal` execution.
#[derive(Debug, Clone, PartialEq)]
pub struct Telemetry {
    /// Protected encrypted weight payload size (bytes).
    pub shard_bytes: u64,
    /// Protected metadata/transform descriptor footprint (bytes).
    pub transform_bytes: u64,
    /// Active runtime arena scratch size (bytes).
    pub runtime_arena_bytes: u64,
    /// High-level model family.
    pub model_kind: ModelKind,
    /// Parameter quantization layout.
    pub quant_mode: QuantMode,
    /// Model hidden dimension.
    pub hidden_dim: u32,
    /// Model feed-forward intermediate dimension.
    pub inter_dim: u32,
    /// Transformer/network layer depth.
    pub num_layers: u32,
    /// Tokenizer vocabulary size (if applicable).
    pub vocab_size: u32,
    /// Active accelerator code.
    pub accel_active: u32,
    /// Whether in-binary distillation protection has tripped.
    pub distill_tripped: bool,
    /// Bitmask of integrity / anti-tamper flags (`0` indicates clean posture).
    pub tamper_flags: u32,
    /// Cumulative inference queries observed in this session.
    pub queries_processed: u64,
    /// Running behavioral distillation anomaly score.
    pub distill_score: f64,
}

impl Telemetry {
    pub(crate) fn from_raw(r: RawTelemetry) -> Self {
        Self {
            shard_bytes: r.shard_bytes,
            transform_bytes: r.transform_bytes,
            runtime_arena_bytes: r.runtime_arena_bytes,
            model_kind: ModelKind::from_u32(r.model_kind),
            quant_mode: QuantMode::from_u32(r.quant_mode),
            hidden_dim: r.hidden_dim,
            inter_dim: r.inter_dim,
            num_layers: r.num_layers,
            vocab_size: r.vocab_size,
            accel_active: r.accel_active,
            distill_tripped: r.distill_tripped != 0,
            tamper_flags: r.tamper_flags,
            queries_processed: r.queries_processed,
            distill_score: r.distill_score,
        }
    }
}

impl fmt::Display for Telemetry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Telemetry(kind={:?}, layers={}, H={}, queries={}, tamper_flags={:#x}, distill={})",
            self.model_kind,
            self.num_layers,
            self.hidden_dim,
            self.queries_processed,
            self.tamper_flags,
            self.distill_tripped
        )
    }
}
