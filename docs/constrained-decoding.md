> **Status:** Implemented upstream in [tyrchen/tensa#220](https://github.com/tyrchen/tensa/pull/220) (Tensa 0.15.0).

# Constrained decoding in Tensa

## Decision and evidence from published 0.14.0

**Yes, to enforce a grammar inside Gemma's existing generation path, change upstream
`tensa-gemma4` and `tensa-gemma4-backbone`.** A change to the umbrella `tensa`
crate alone cannot do this. A separate client could implement its own prompt,
KV, projection and sampling loop using lower-level primitives. That would duplicate
the very engine the embedding application relies on.

Source coordinates below are relative to each published crate's `src/`.

- `tensa-gemma4/engine.rs:32–44,210,251–295` exposes sampling parameters, a
  backbone accessor, prompt preparation and streaming callbacks. Prepared token
  IDs, cache metadata and images are crate-private (`prompt.rs:79–85`). A delta
  arrives after selection. The initial sample occurs at `engine.rs:412`, with
  asynchronous slot submissions at 465 and 543 and a sampled ID read at 569.
- `tensa-gemma4-backbone/backbone.rs:63–72,464,781,876,961,1076` exposes
  prefill, single-step and pipelined decode, sampling and a hidden vector.
  `decode_step` returns a token ID. Weights and kernels are accessible at 401
  and 413, but the built-in readout at 1817–1886 is private. Greedy decoding
  fuses the head and argmax, while stochastic decoding passes private logits
  through a histogram sampler. Neither accepts a mask.
- Qwen already has the useful abstraction. See `tensa-qwen4/engine/mtp.rs:223–276`
  for the fallible driver and `tokenizer/guidance.rs:42–90,121–144` for the
  tokenizer factory and matcher. `engine/model.rs:14571–14615` drives the session.
  `engine/session.rs:741–807,930–956,1098–1168` masks the last prefill chunk,
  commits the first non-EOS token, and repeats for decode. A mask bypasses
  fused greedy argmax (`engine/model.rs:12536–12563,12649`). The simpler
  callback at 13692 lacks separate error, stop and unconstrained outcomes.

## Ownership and proposed Rust API

A token is legal only if its **decoded bytes** can extend the committed prefix
under the current grammar. A successful JSON response additionally requires a
complete value that passes validation. A legal prefix can still run out of tokens.
HTTP formatting, tokenizer semantics and GPU scheduling therefore need distinct owners.

Keep `tensa-core` focused on backend resources (`model_runtime.rs:27`).
Keep leases, loading and eviction in `tensa-runtime` (`model.rs:126,139`).
Neither needs an llguidance dependency. Add a small `tensa-guidance` crate with
the following public contracts and optional `llguidance` and `hf` implementations.
Both LM engines depend on the contracts. The server translates wire formats
at its adapter boundary (`tensa-server/host/adapter.rs:260`). Direct native
callers use exactly the same typed request. ASR and non-LM users pay no tokenizer cost.

```rust
use std::sync::Arc;
use serde_json::Value;

#[derive(Clone, Debug)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { name: String, description: Option<String>, schema: Value, strict: bool },
}

pub enum Mask<'a> {
    Free,
    Allow(&'a [u32]),
    Stop,
}

pub trait TokenConstraint: Send {
    fn next_mask(&mut self) -> Result<Mask<'_>, GuidanceError>;
    fn commit(&mut self, token: u32) -> Result<(), GuidanceError>;
    fn accepting(&self) -> Result<bool, GuidanceError>;
}

pub trait CompiledGrammar: Send + Sync {
    fn start(&self) -> Result<Box<dyn TokenConstraint>, GuidanceError>;
    fn validate(&self, content: &str) -> Result<(), GuidanceError>;
}

pub trait GuidanceFactory: Send + Sync {
    fn compile(&self, format: &ResponseFormat)
        -> Result<Arc<dyn CompiledGrammar>, GuidanceError>;
}

// In the llguidance feature, shared by HF and custom adapters.
pub trait TokenizerBridge {
    fn token_env(&self) -> Result<llguidance::toktrie::TokEnv, GuidanceError>;
    fn eos_ids(&self) -> &[u32];
    fn fingerprint(&self) -> [u8; 32];
}

// In each engine's serializable options, defaulting to Text.
pub struct GenerationOptions {
    pub max_tokens: usize,
    pub response_format: ResponseFormat,
    // Existing sampling fields remain.
}
```

Use a typed `GuidanceError` for invalid schemas, unsupported grammar features,
tokenizer mismatch, empty masks, illegal commits, resource limits and incomplete
output. Expose capabilities separately for JSON, schema, reasoning, tools and
streaming. Preserve existing struct literals by introducing a new options
wrapper or entry point during migration. Keep the mutable driver in the session.
The engine builds it once before prefill. A text session has no driver.

## Execution contract

1. **Bind the vocabulary once per resident checkpoint.** Build TokTrie from the
   exact tokenizer, including byte fallback, added tokens, special-token policy,
   canonical EOS and alternative turn terminators. Verify ID coverage and mapped
   vocabulary order. Use original IDs for masks and commits. For a compact head
   map each row through the compact-to-original table before testing its bit.
   Reject incompatible vocabularies. Never treat an absent bit as permitted.
2. **Compile before sending headers.** Validate the schema with external retrieval
   disabled. Bound schema size, nesting, parser work and concurrent compilation.
   Cache immutable grammar artifacts or parser templates and validators by
   tokenizer fingerprint, EOS policy, canonical schema, dialect and compiler options.
   Bound cache bytes and entries, deduplicate concurrent builds and release with
   the resident model. Each sequence gets fresh mutable state. A KV prefix hit
   does not imply a grammar state hit.
3. **Mask the very first sample.** Compute the initial mask before the last
   prefill readout, including on cached and multimodal paths. For CPU sampling
   exclude denied IDs before argmax, top-k, top-p and normalization. For Metal
   or CUDA upload ceil(vocab / 32) words into a reusable per-slot buffer.
   Keep the buffer alive and unchanged until its command completes. Apply the
   bit test after finite score transforms such as softcapping, before reductions.
   A softcap applied to negative infinity could reintroduce denied candidates.
   Detect an empty allowed set before sampling.
4. **Respect the dependency between steps.** Read the selected ID, check EOS,
   commit exactly once, then compute the next mask. A prefetched next sample
   cannot depend on a token the matcher has yet to see. Start Gemma with one
   in-flight constrained sample. Split forward from readout to overlap the
   next forward with CPU mask computation only after its input ID is known.
   Preserve ordinary pipelining for text. Disable speculative decode until
   branch-local masks, commit and rollback are supported and tested.
5. **Handle control tokens explicitly.** Initially disable reasoning and reject
   tools and arbitrary stop strings in JSON mode. Later use a template-aware
   state machine for reasoning, final answer and tool arguments. Consume the
   closing reasoning control ID before activating the answer mask. For tokens
   that straddle a boundary, feed the suffix bytes or reject that tokenizer
   configuration. Select a tool before compiling its argument schema. Never
   interpret a literal delimiter inside a JSON string as a control event.
6. **Finish honestly.** Allow EOS only at an accepting state and check every
   alternative EOS ID. Distinguish grammar stop, cancellation, length exhaustion
   and errors. Validate decoded content before reporting success. Atomic delivery
   buffers until validation. Incremental streaming may expose legal prefixes only
   with a documented terminal error on truncation or failed validation. Never
   retry after emission. Cancel pending work on disconnect and drain GPU fences
   before reuse.

## Migration and verification

Extract Qwen's factory and driver first, preserving its existing mapped-mask
kernels. Add masked readout to Gemma's backbone for both greedy and sampled
paths, then thread the driver through Gemma prefill and decode. Future engines
implement the same contract at their sampling boundary. Test CPU versus GPU
allowed-ID parity, first-token masks, cached prompts, EOS aliases, empty masks,
concurrent slots, truncation, cancellation and ordinary text throughput.

Once both engines implement the contract, Tensamo forwards the typed format,
maps errors and records usage. Remove the local Qwen driver, Gemma prompt
instruction, fence removal and retry. Keep final validation in the shared
generation implementation and keep the HTTP acceptance tests.
