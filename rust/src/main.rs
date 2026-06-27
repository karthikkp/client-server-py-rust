use clap::{Parser, Subcommand};

mod kv_cache;
mod tokenizer;

#[derive(Parser)]
#[command(name = "ie", about = "Inference Engineering — Rust experiments")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Verify the setup works
    Hello,
    /// Show environment info
    Info,
    /// Run KV cache demo
    KvDemo,
    /// Tokenize input text
    Tokenize {
        /// Text to tokenize
        text: String,
    },
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Hello => println!("🚀 Inference Engineering — Rust setup OK!"),
        Commands::Info => {
            println!("Rust inference engineering tool");
            println!("Arch: {}", std::env::consts::ARCH);
            println!("OS:   {}", std::env::consts::OS);
        }
        Commands::KvDemo => kv_cache::demo()?,
        Commands::Tokenize { text } => tokenizer::demo(&text)?,
    }

    Ok(())
}