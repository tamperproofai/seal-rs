use seal_runtime::{Accel, SealCliRunner, SealModel};
use std::env;

fn main() -> seal_runtime::Result<()> {
    let args: Vec<String> = env::args().collect();
    let seal_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("./tinyllm_demo.seal");
    let prompt = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("Summarize clinical triage note");

    // 1. Standalone CLI runner mode (works directly with the downloaded `seal_cli` demo bundle)
    if let Ok(cli) = SealCliRunner::new("./seal_cli") {
        let out = cli.run_prompt(seal_path, prompt, 6, Accel::Cpu)?;
        println!(
            "CLI output: next={:?} decoded={:?}",
            out.next_token, out.decoded_text
        );
        return Ok(());
    }

    // 2. Native shared-library RAII SDK mode (set SEAL_RUNTIME_LIB to libmodelshield.so/.dylib)
    let mut model = SealModel::builder(seal_path).accel(Accel::Auto).open()?;
    let gen = model.generate(&[1, 5, 9, 13], 6, 5)?;
    let tel = model.telemetry()?;
    let receipt = model.receipt_json(1)?;
    println!("tokens={:?} telemetry={tel}", gen.tokens);
    println!("receipt={receipt}");
    Ok(())
}
