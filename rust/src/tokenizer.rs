//! Tokeniser internals — BPE fundamentals.
//!
//! Covers the core ideas behind byte-pair encoding as used in
//! GPT-2, Llama, and most modern LLMs.

use anyhow::Result;

/// A minimal BPE tokenizer for learning purposes.
///
/// Production tokenizers (HuggingFace `tokenizers`, SentencePiece)
/// handle Unicode normalisation, pre-tokenisation regex, and
/// merge files. This strips it down to the core loop.
pub struct BPETokenizer {
    /// Ordered merge rules: (pair_to_merge, new_token_id)
    merges: Vec<((String, String), usize)>,
}

impl BPETokenizer {
    pub fn new(merges: Vec<((String, String), usize)>) -> Self {
        Self { merges }
    }

    /// Apply BPE merges to a sequence of tokens.
    pub fn encode(&self, tokens: &mut Vec<String>) {
        loop {
            // Find the highest-priority merge pair
            let mut best_pair: Option<(usize, usize)> = None; // (merge_idx, position)
            let mut best_merge_idx = usize::MAX;

            for i in 0..tokens.len().saturating_sub(1) {
                let pair = (&tokens[i], &tokens[i + 1]);
                for (merge_idx, ((a, b), _)) in self.merges.iter().enumerate() {
                    if pair.0 == a && pair.1 == b && merge_idx < best_merge_idx {
                        best_merge_idx = merge_idx;
                        best_pair = Some((merge_idx, i));
                        break; // First match at this position, check next position
                    }
                }
            }

            let Some((merge_idx, pos)) = best_pair else { break };
            let new_token = self.merges[merge_idx].0.clone().0 + &self.merges[merge_idx].0.clone().1;

            // Merge: remove two tokens, insert merged
            tokens.remove(pos + 1);
            tokens[pos] = new_token;

            if tokens.len() == 1 {
                break;
            }
        }
    }
}

/// Estimate tokens per character for common models.
pub fn tokens_per_char(model_context: usize, vocab_size: usize) -> f64 {
    // Heuristic: average tokens per character ≈ 0.25–0.4 for English
    // This varies by language, tokenizer, and context length
    0.3 // rough average
}

/// Calculate max tokens that fit in context window for a given byte budget.
pub fn max_tokens_for_bytes(context_window: usize, bytes: usize, chars_per_token: f64) -> usize {
    let estimated_tokens = (bytes as f64 * chars_per_token) as usize;
    estimated_tokens.min(context_window)
}

pub fn demo(text: &str) -> Result<()> {
    println!("=== Tokenizer Demo ===\n");
    println!("Input: \"{text}\"");
    println!("Byte length: {}", text.len());
    println!("Char length: {}", text.chars().count());

    // Simple character-level tokenisation
    let chars: Vec<String> = text.chars().map(|c| c.to_string()).collect();
    println!("Character tokens: {chars:?}");
    println!("Token count: {}", chars.len());

    // BPE merge demo
    let merges = vec![
        (("h".into(), "e".into()), 0),
        (("th".into(), "e".into()), 1),
        (("in".into(), "g".into()), 2),
    ];

    let mut tokenizer = BPETokenizer::new(merges);
    let mut tokens = chars;
    tokenizer.encode(&mut tokens);
    println!("\nAfter BPE merges: {tokens:?}");

    // Token budget estimation
    println!("\n--- Token Budget Estimation ---");
    for (model, ctx) in [("GPT-2", 1024), ("Llama-3-8B", 8192), ("Llama-3-70B", 8192)] {
        let max_tokens = max_tokens_for_bytes(ctx, text.len(), 4.0); // ~4 chars/token
        println!("  {model:15}  context={ctx:5}  max_tokens≈{max_tokens}");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_basic() {
        let merges = vec![
            (("h".into(), "e".into()), 0),
            (("he".into(), "l".into()), 1),
        ];
        let tokenizer = BPETokenizer::new(merges);
        let mut tokens = vec!["h".into(), "e".into(), "l".into(), "l".into(), "o".into()];
        tokenizer.encode(&mut tokens);
        assert!(tokens.len() < 5); // Should have merged
    }

    #[test]
    fn test_max_tokens() {
        let result = max_tokens_for_bytes(4096, 16000, 4.0);
        assert_eq!(result, 4000); // 16000/4 = 4000, within 4096
    }
}