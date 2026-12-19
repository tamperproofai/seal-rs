# `seal-runtime` (`tamperproofai/seal-rs`)

Official, **zero-secret** Rust runtime SDK for loading and running compiled `.seal` AI model binaries from [Tamper Proof AI](https://tamperproof.io).

- Contains **zero** compiler source code, **zero** private keys, and **zero** proprietary model transforms.
- Zero external crate dependencies (`std` only) for fast, hermetic enterprise builds.
- Covers decoder LLMs (`generate`), bidirectional encoders (`encode` for BERT/MiniLM), ONNX/continuous models (`forward_vec`), universal compiled graphs (`forward_graph`), live tamper/distillation `Telemetry`, signed Ed25519 audit receipts (`receipt_json`), lease revocation (`apply_lease_json`), and the standalone `SealCliRunner` wrapper.

## Installation

Add `seal-runtime` directly from GitHub in your `Cargo.toml`:

```toml
[dependencies]
seal-runtime = { git = "https://github.com/tamperproofai/seal-rs" }
```

## Usage

### Shared Library SDK (`libmodelshield.so` / `libmodelshield.dylib`)

```rust
use seal_runtime::{Accel, SealModel};

fn main() -> seal_runtime::Result<()> {
    let mut model = SealModel::builder("./guarded_llm.seal")
        .accel(Accel::Auto)
        .open()?;

    let out = model.generate(&[1, 5, 9, 13], 8, 5)?;
    println!("generated tokens: {:?}", out.tokens);

    let tel = model.telemetry()?;
    println!("{tel}");

    let signed_receipt = model.receipt_json(1)?;
    println!("{signed_receipt}");
    Ok(())
}
```

### Standalone Self-Contained CLI Demo (`seal_cli`)

```rust
use seal_runtime::{Accel, SealCliRunner};

fn main() -> seal_runtime::Result<()> {
    let runner = SealCliRunner::new("./seal_cli")?;
    let res = runner.run_prompt("./tinyllm_demo.seal", "Summarize clinical triage note", 6, Accel::Cpu)?;
    println!("decoded={:?}", res.decoded_text);
    Ok(())
}
```

## Website & Docs

- Website: https://tamperproof.io
- Container Demo: https://github.com/tamperproofai/seal-docker
- Contact: sales@tamperproof.io
