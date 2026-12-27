//! `cluaiz import <pack folder>`: converts a Pack-of-Pups folder (LoyalAI's ternary Qwen4-35B-A3B pack)
//! into one GGUF in the model folder and registers it, so `cluaiz run <id>` and the chat API load it
//! like any other GGUF. The same import runs through CEP `models.import`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use clap::Args;
use color_eyre::eyre::eyre;
use color_eyre::Result;
use colored::Colorize;

use crate::ui::spinner::Spinner;

#[derive(Args)]
pub struct ImportArgs {
    /// The pack folder: pack.json, its safetensors files, config.json and the tokenizer files
    pub pack_dir: String,
    /// The id the model gets in the model folder
    #[arg(long, default_value = cluaiz_models::pups::DEFAULT_IMPORT_ID)]
    pub id: String,
    /// An MTP GGUF of this model: its MTP block is merged in as the last block
    #[arg(long)]
    pub mtp: Option<String>,
    /// Replace the model that has this id
    #[arg(long)]
    pub force: bool,
}

pub async fn execute(args: ImportArgs) -> Result<()> {
    let pack_dir = PathBuf::from(&args.pack_dir);
    if !pack_dir.join("pack.json").is_file() {
        return Err(eyre!("{} is not a pack folder (it holds no pack.json)", pack_dir.display()));
    }
    let spinner = Arc::new(Spinner::start("Importing the pack"));
    let bar = Arc::clone(&spinner);
    let progress = move |done: u64, total: u64| {
        bar.set_message(format!(
            "Importing the pack {:.0}% ({:.2} of {:.2} GB)",
            100.0 * done as f64 / total.max(1) as f64,
            cluaiz_core::units::bytes_to_gb(done),
            cluaiz_core::units::bytes_to_gb(total),
        ));
    };
    // Ctrl+C stops the import after the tensor it is writing; the partial file is removed
    let cancel = Arc::new(AtomicBool::new(false));
    let id = args.id;
    let mtp = args.mtp.map(PathBuf::from);
    let force = args.force;
    let stop = Arc::clone(&cancel);
    let import = tokio::task::spawn_blocking(move || {
        cluaiz_models::pups::import_to_vault(
            pack_dir,
            &id,
            mtp,
            force,
            Some(stop),
            Some(Box::new(progress)),
        )
    });
    tokio::spawn({
        let cancel = Arc::clone(&cancel);
        async move {
            while tokio::signal::ctrl_c().await.is_ok() {
                cancel.store(true, Ordering::Relaxed);
            }
        }
    });
    let imported = import
        .await
        .map_err(|error| eyre!("the import stopped: {error}"))?
        .map_err(|error| eyre!("{error:#}"))?;
    drop(spinner);

    let report = imported.report;
    println!("\n  {} Model imported and registered!", "✅".green().bold());
    println!("  ┌─────────────────────────────────────────────────────────────┐");
    println!("  │ 🆔 Registered ID:  {}", imported.model_id.cyan().bold());
    println!("  │ 📁 Vault Path:     {}", report.gguf_path.parent().map(|p| p.display().to_string()).unwrap_or_default().yellow());
    println!(
        "  │ 📦 GGUF:           {} tensors, {:.2} GB, {:.0} s",
        cluaiz_core::units::group_digits(report.tensor_count as u64),
        cluaiz_core::units::bytes_to_gb(report.total_bytes),
        report.elapsed_secs
    );
    println!("  │ 🚀 Run Command:   {}", format!("cluaiz run {}", imported.model_id).green().bold());
    println!("  └─────────────────────────────────────────────────────────────┘\n");
    Ok(())
}
