//! Rewrite a CoNLL-U file with a Grew rule file, as `grew transform -config sud` does.
//!
//! Usage: cargo run --release --example grs -- <file.grs> <strategy> <input.conllu> <output.conllu> [threads] [hits.tsv]

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use rustypipe::conllu::read_conllu;
use rustypipe::grs::engine::Grs;
use rustypipe::grs::parser::{parse_file, parse_strategy};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (grs, strategy, input, output) = match &args[..] {
        [_, grs, strategy, input, output, ..] if args.len() <= 7 => (grs, strategy, input, output),
        _ => {
            eprintln!("usage: grs <file.grs> <strategy> <input.conllu> <output.conllu> [threads] [hits.tsv]");
            std::process::exit(2);
        }
    };
    let threads = args.get(5).map_or(Ok(1), |t| t.parse())?;

    let grs = Grs::new(&parse_file(Path::new(grs))?, &parse_strategy(strategy)?)?;
    let sentences = read_conllu(&std::fs::read_to_string(input)?)?;

    let start = Instant::now();
    let text = grs.transform(&sentences, threads)?;
    eprintln!("{} sentences in {:.2} s on {threads} threads", sentences.len(), start.elapsed().as_secs_f64());
    std::fs::write(output, text)?;

    if let Some(path) = args.get(6) {
        let hits: String = grs.hits().map(|(name, n)| format!("{name}\t{n}\n")).collect();
        std::fs::write(path, hits)?;
    }
    Ok(())
}
