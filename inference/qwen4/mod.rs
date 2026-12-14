//! The `qwen4exp` architecture of llama.cpp's files, which Qwen4-35B-A3B
//! is of, written as a sequence of operations on a [`Device`]. It is
//! Qwen3.5's hybrid, three layers of Gated DeltaNet linear attention and
//! then one of full attention, with four things changed.
//!
//! The residual is not one stream but several side by side, four in the
//! model, a row of them per token. No layer normalizes it. Ahead of each
//! block the streams are normalized, each by its own root mean square, and
//! mixed into the one row the block reads: each stream's share of each
//! element is a gate, which a projection down to a few dimensions and back
//! up works out from all the streams together. The block's output then
//! goes back into every stream, each taking a share of its own that the
//! same projection gives. The model's last mixing is its output norm.
//!
//! A full attention layer attends over some of the positions before a
//! token, not all of them. The positions come in blocks of four. A second,
//! small set of keys, the indexer's, is kept beside the layer's own, a
//! mean of them per block, and a token's indexer query scores every whole
//! block before it. The token attends over the blocks that score highest,
//! 512 of them in the model, and over the positions since the last whole
//! block. Up to that many blocks every one is picked, and the layer is
//! plain attention. The scoring runs on the host, from keys and queries
//! read back from the device.
//!
//! The feed-forward network is a mixture of experts: a router picks a few
//! of them for each token, eight of 256 in the model, and the token's
//! output is theirs, summed by the softmax of their scores, plus that of
//! one expert every token goes through, gated on its own.
//!
//! One early layer first mixes in what a table holds for the n-grams the
//! token ends: the token's and the one or two before it are hashed into
//! rows of the table, sixteen in the model, which gate themselves into
//! each stream. The table is most of a third of the file, 160 million rows
//! in the model, and stays in the file on the host: a token reads the few
//! rows it hashes to.
//!
//! The file stores the value heads of linear attention in the order
//! llama.cpp's kernels want, in which value head `h` shares key head
//! `h % n_k`; they are put back into the checkpoint's order, in which value
//! head `h` shares key head `h / (n_v / n_k)`, as the loader reads them. It
//! ends with a layer that predicts the token after the next, which is not
//! loaded: the model does not draft.

use std::{collections::HashMap, sync::Arc};

use rayon::prelude::*;

use crate::{
    gpu::{
        CACHE_BLOCK, CONV_KERNEL, Device, Tensor, cache_bytes,
        float::{from_f16, to_bf16},
        quant,
    },
    inference::{Gguf, LanguageModel, Memory, Result, gguf, quants},
    model::gguf::Value,
};

/// What a file of the architecture calls it.
pub const ARCHITECTURE: &str = "qwen4exp";

/// The table of n-grams in a file.
const NGRAM_TABLE: &str = "per_layer_token_embd.weight";

/// Batches of the device's that a pass runs as one. A batch reads the
/// matrices of every expert its tokens go through once, however many of
/// them do, and the experts are most of the model: a batch of 64 tokens
/// goes through most of the 256 experts of a layer, so that reading them
/// is most of its time, and four times the tokens read little more. On an
/// M5, a page is read at 275 tokens a second 64 at a time and at 390 with
/// 256. With 512 the activations take 185 MB more, which on a machine the
/// model only just fits left its weights less room than they need, and
/// the page was read slower.
const BATCHES: usize = 4;

/// The architecture, read from the GGUF metadata.
#[derive(Debug)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    /// Streams the residual is kept as, and the dimensions the mixing of
    /// them goes down to.
    pub streams: usize,
    pub mix_rank: usize,
    /// Full attention: heads, key/value heads, their width, and how much of
    /// each head rotary position embeddings rotate.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub rope_theta: f32,
    /// Whether each layer is linear attention rather than full.
    pub linear: Vec<bool>,
    /// Linear attention: key heads, value heads, and the width of both.
    pub k_heads: usize,
    pub v_heads: usize,
    pub state_dim: usize,
    /// The experts of a layer, how many a token goes through, how wide
    /// each is inside, and how wide the one every token goes through is.
    pub experts: usize,
    pub experts_used: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    /// How full attention picks the positions it attends over, if it does.
    pub index: Option<Indexing>,
    /// The table of n-grams and the layer it is mixed in ahead of, if the
    /// model has one.
    pub ngrams: Option<Ngrams>,
    pub eps: f32,
    pub vocab: usize,
    /// Positions the model was trained for.
    pub context_length: usize,
}

/// How a full attention layer picks the positions a token attends over.
#[derive(Debug)]
pub struct Indexing {
    /// Heads of the indexer's query, and the width of each and of a key.
    pub heads: usize,
    pub dim: usize,
    /// Positions to a block, and the most blocks a token attends over.
    pub block: usize,
    pub most: usize,
}

/// The table of n-grams: a token and the ones before it, up to `size` of
/// them together, are hashed into `heads` rows for each length from two
/// up, each `row` wide.
#[derive(Debug)]
pub struct Ngrams {
    /// The layer the table is mixed in ahead of.
    pub layer: usize,
    pub size: usize,
    pub heads: usize,
    pub row: usize,
    /// Taps of the convolution over the tokens.
    pub kernel: usize,
    /// The token that ends a text: an n-gram does not reach across it.
    pub end: u32,
    /// What each token of an n-gram is multiplied by, the latest first,
    /// and for each row hashed to, the first row of its part of the table
    /// and how many rows the part has.
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub sizes: Vec<u64>,
}

impl Config {
    pub fn load(gguf: &Gguf) -> Result<Self> {
        let arch = gguf.str("general.architecture")?;
        if arch != ARCHITECTURE {
            return Err(format!("the '{arch}' architecture is not supported").into());
        }
        let key = |name: &str| gguf.u32(&format!("{arch}.{name}")).map(|v| v as usize);
        // The last blocks of a file predict further tokens, to draft with:
        // they are left out.
        let nextn = gguf
            .get(&format!("{arch}.nextn_predict_layers"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0) as usize;
        let blocks = key("block_count")?;
        if nextn >= blocks {
            return Err("every layer of the model predicts further tokens".into());
        }
        let layers = blocks - nextn;
        let linear = match gguf.get(&format!("{arch}.attention.recurrent_layers")) {
            Some(Value::Array(values)) if values.len() >= layers => values[..layers]
                .iter()
                .map(|v| {
                    v.as_bool()
                        .ok_or("the list of linear layers is not of booleans")
                })
                .collect::<std::result::Result<Vec<_>, _>>()?,
            Some(_) => return Err("the list of linear layers is not one for each layer".into()),
            None => {
                let interval = key("full_attention_interval").unwrap_or(4);
                if interval == 0 {
                    return Err("full attention every zero layers".into());
                }
                (0..layers)
                    .map(|i| !(i + 1).is_multiple_of(interval))
                    .collect()
            }
        };
        let per_layer = |name: &str| -> Result<Vec<usize>> {
            let name = format!("{arch}.{name}");
            match gguf.get(&name) {
                Some(Value::Array(values)) if values.len() >= layers => values[..layers]
                    .iter()
                    .map(|v| Ok(v.as_i64().ok_or(format!("{name} is not of numbers"))? as usize))
                    .collect(),
                Some(Value::Array(_)) => Err(format!("{name} is not one for each layer").into()),
                Some(value) => {
                    let value = value.as_i64().ok_or(format!("{name} is not a number"))?;
                    Ok(vec![value as usize; layers])
                }
                None => Err(format!("the file has no {name}").into()),
            }
        };
        let expert_width = per_layer("expert_feed_forward_length")?;
        if expert_width.iter().any(|&w| w != expert_width[0]) {
            return Err("the experts are not as wide in every layer".into());
        }
        // The full attention layers that pick what they attend over say
        // how many positions go to a block, the same in each; a file
        // whose layers all say none attends over every position.
        let ratios = match gguf.get(&format!("{arch}.attention.compress_ratios")) {
            Some(_) => per_layer("attention.compress_ratios")?,
            None => vec![0; layers],
        };
        let block = (0..layers)
            .filter(|&i| !linear[i])
            .map(|i| ratios[i])
            .max()
            .unwrap_or(0);
        if (0..layers).any(|i| !linear[i] && ratios[i] != block) {
            return Err("the full attention layers do not share one size of block".into());
        }
        let index = if block == 0 {
            None
        } else {
            let top = key("attention.indexer.top_k")?;
            if block == 1 || !top.is_multiple_of(block) || top == 0 {
                return Err(
                    format!("blocks of {block} positions do not divide the {top} picked").into(),
                );
            }
            Some(Indexing {
                heads: key("attention.indexer.head_count")?,
                dim: key("attention.indexer.key_length")?,
                block,
                most: top / block,
            })
        };
        let config = Self {
            hidden: key("embedding_length")?,
            layers,
            streams: key("hyper_connection.count")?,
            mix_rank: key("hyper_connection.low_rank")?,
            heads: key("attention.head_count")?,
            kv_heads: key("attention.head_count_kv")?,
            head_dim: key("attention.key_length")?,
            rot_dim: key("rope.dimension_count")?,
            rope_theta: gguf.f32(&format!("{arch}.rope.freq_base"))?,
            linear,
            k_heads: key("ssm.group_count")?,
            v_heads: key("ssm.time_step_rank")?,
            state_dim: key("ssm.state_size")?,
            experts: key("expert_count")?,
            experts_used: key("expert_used_count")?,
            expert_width: expert_width[0],
            shared_width: key("expert_shared_feed_forward_length")?,
            index,
            ngrams: Ngrams::load(gguf, arch, layers)?,
            eps: gguf.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))?,
            vocab: gguf.info("token_embd.weight")?.dims[1],
            context_length: key("context_length")?,
        };
        if config.streams < 2 || config.mix_rank == 0 {
            return Err("the residual is not several streams to mix".into());
        }
        if key("ssm.conv_kernel")? != CONV_KERNEL {
            return Err("the convolution kernel is not four wide".into());
        }
        if key("ssm.inner_size")? != config.v_dim() {
            return Err("the linear attention sizes disagree".into());
        }
        if !config.v_heads.is_multiple_of(config.k_heads) {
            return Err("value heads are not a multiple of key heads".into());
        }
        if !config.head_dim.is_multiple_of(CACHE_BLOCK) {
            return Err("the attention heads are not whole blocks of the caches".into());
        }
        if key("attention.value_length")? != config.head_dim {
            return Err("the attention values are not as wide as the keys".into());
        }
        if config.rot_dim > config.head_dim
            || config
                .index
                .as_ref()
                .is_some_and(|ix| config.rot_dim > ix.dim)
        {
            return Err("more of a head is rotated than it is wide".into());
        }
        if config.experts_used == 0 || config.experts_used > config.experts {
            return Err("a token goes through more experts than there are".into());
        }
        // Scaled rotary positions, which llama.cpp reads for other models,
        // are not implemented.
        if gguf
            .keys()
            .any(|k| k.starts_with(&format!("{arch}.rope.scaling.")))
        {
            return Err("scaled rotary positions are not implemented".into());
        }
        // The embedding table is looked up row by row as the model runs,
        // and the head's rows are the logits: both must be what the model
        // expects, or the first token would find out.
        let embedding = gguf.info("token_embd.weight")?;
        if embedding.dims.len() != 2 || embedding.dims[0] != config.hidden {
            return Err("the embedding table is not a row per token of the hidden width".into());
        }
        gguf::row_bytes(embedding.dtype, config.hidden)
            .map_err(|e| format!("the embedding table cannot be read: {e}"))?;
        let head = gguf.info("output.weight")?;
        if head.dims.len() != 2 || head.dims[1] != config.vocab || head.dims[0] != config.hidden {
            return Err("the output projection is not a row per token of the vocabulary".into());
        }
        Ok(config)
    }

    /// The device memory the model in `gguf`, configured as this, takes on
    /// a device that takes its experts as the file has them: `per_sequence`
    /// is for a sequence's recurrent states, and `per_token` for the
    /// key/value caches and the rotary position table. The experts count
    /// whether the device holds them or runs them where the file is
    /// mapped: the host wants them in memory either way, and a context
    /// sized as if they took none would leave them no room. Fails if the
    /// file does not say how big one of its tensors is.
    pub fn memory(&self, gguf: &Gguf, batch: usize) -> Result<Memory> {
        let c = self;
        let batch = batch * BATCHES;
        // Every tensor goes to the device but the two tables looked up on
        // the host and the layers left out, in the format the device holds
        // it in: the experts as they are, another matrix of a format no
        // device takes quantized again as Q8_0, and one of floats rounded
        // to bf16.
        let left_out = |name: &str| {
            name.strip_prefix("blk.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|layer| layer.parse::<usize>().ok())
                .is_some_and(|layer| layer >= c.layers)
        };
        let mut weights = 0;
        for name in gguf.tensors() {
            if name == "token_embd.weight" || name == NGRAM_TABLE || left_out(name) {
                continue;
            }
            let info = gguf.info(name)?;
            let elements: usize = info.dims.iter().product();
            weights += match info.dtype {
                gguf::F32 | gguf::F16 if info.dims.len() == 2 => elements * 2,
                gguf::F32 | gguf::F16 | gguf::BF16 | gguf::Q4_0 | gguf::Q8_0 => info.size()?,
                _ if info.dims.len() == 2 => elements / quant::BLOCK * quants::Q8_0_BYTES,
                _ => info.size()?,
            };
        }
        let linear = c.linear.iter().filter(|&&l| l).count();
        let attention = c.layers - linear;
        let ngram_state = c.ngrams.as_ref().map_or(0, |n| n.reach() * c.width());
        // The activations of a batch, and the copy a mark keeps of a
        // sequence's states.
        let activations = batch * c.widths().iter().sum::<usize>()
            + c.vocab
            + c.width()
            + c.experts
            + linear * (c.conv_width() + c.ssm_width())
            + ngram_state;
        let sequence = linear * (2 * c.conv_width() + c.ssm_width()) + ngram_state;
        let kv_dim = c.kv_heads * c.head_dim;
        Ok(Memory {
            fixed: (weights + 4 * activations) as u64,
            per_sequence: 4 * sequence as u64,
            per_token: (2 * attention * cache_bytes(kv_dim) + 4 * c.rot_dim) as u64,
        })
    }

    /// Activations per token of each of the forward pass's per-token
    /// buffers, in the order [`State::per_token`] has them.
    fn widths(&self) -> [usize; PER_TOKEN] {
        let q_dim = self.heads * self.head_dim;
        let kv_dim = self.kv_heads * self.head_dim;
        let (k_dim, v_dim) = (self.k_dim(), self.v_dim());
        let used = self.experts_used;
        let (index_q, index_k, picked) = match &self.index {
            Some(ix) => (ix.heads * ix.dim, ix.dim, ix.most),
            None => (1, 1, 1),
        };
        [
            self.width(),
            self.width(),
            self.mix_rank,
            self.streams,
            self.width(),
            self.hidden,
            self.hidden,
            self.hidden,
            q_dim.max(k_dim),
            q_dim,
            kv_dim.max(k_dim),
            kv_dim.max(v_dim),
            q_dim.max(v_dim),
            2 * k_dim + v_dim,
            v_dim,
            2 * self.v_heads,
            self.experts,
            used,
            used,
            used * self.expert_width,
            used * self.expert_width,
            used * self.hidden,
            self.shared_width,
            self.shared_width,
            1,
            index_q,
            index_k,
            picked,
            self.ngrams.as_ref().map_or(1, |n| n.width()),
        ]
    }

    /// Activations of a token's residual: its streams side by side.
    fn width(&self) -> usize {
        self.streams * self.hidden
    }

    /// Activations of a linear layer's convolution state: the tokens before
    /// the batch, a row of channels each.
    fn conv_width(&self) -> usize {
        (CONV_KERNEL - 1) * (2 * self.k_dim() + self.v_dim())
    }

    /// Activations of a linear layer's recurrent state: a matrix per value
    /// head.
    fn ssm_width(&self) -> usize {
        self.v_heads * self.state_dim * self.state_dim
    }

    fn k_dim(&self) -> usize {
        self.k_heads * self.state_dim
    }

    fn v_dim(&self) -> usize {
        self.v_heads * self.state_dim
    }
}

impl Ngrams {
    /// What the file says of its table of n-grams, if it has one.
    fn load(gguf: &Gguf, arch: &str, layers: usize) -> Result<Option<Self>> {
        let Some(Value::Array(at)) = gguf.get(&format!("{arch}.ple.layers")) else {
            return Ok(None);
        };
        let [layer] = at.as_slice() else {
            return Err("the table of n-grams is not mixed in at one layer".into());
        };
        let layer = layer.as_i64().ok_or("the n-grams' layer is not a number")? as usize;
        if layer >= layers {
            return Err(format!("the n-grams are mixed in at layer {layer} of {layers}").into());
        }
        let key = |name: &str| gguf.u32(&format!("{arch}.{name}")).map(|v| v as usize);
        let numbers = |name: &str| -> Result<Vec<u64>> {
            gguf.array(&format!("{arch}.ple.{name}"))?
                .iter()
                .map(|v| Ok(v.as_i64().ok_or(format!("{name} is not of numbers"))? as u64))
                .collect()
        };
        let ngrams = Self {
            layer,
            size: key("ple.ngram_size")?,
            heads: key("ple.heads_per_ngram")?,
            row: key("embedding_length_per_layer_input")?,
            kernel: key("ple.conv_kernel")?,
            end: key("ple.eos_token_id")? as u32,
            multipliers: numbers("layer_multipliers")?,
            offsets: numbers("head_offsets")?,
            sizes: numbers("head_vocab_sizes")?,
        };
        let rows = ngrams.rows();
        if ngrams.size < 2 || ngrams.heads == 0 || ngrams.kernel == 0 {
            return Err("the n-grams are not of two tokens or more".into());
        }
        if ngrams.multipliers.len() < ngrams.size
            || ngrams.offsets.len() < rows
            || ngrams.sizes.len() < rows
        {
            return Err("the file does not say how each n-gram is hashed".into());
        }
        // Every row a token can hash to is in the table.
        let table = gguf.info(NGRAM_TABLE)?;
        if table.dims.len() != 2 || table.dims[0] != ngrams.row {
            return Err(
                "the table of n-grams does not have rows of the width the file says".into(),
            );
        }
        gguf::row_bytes(table.dtype, ngrams.row)
            .map_err(|e| format!("the table of n-grams cannot be read: {e}"))?;
        for h in 0..rows {
            if ngrams.sizes[h] == 0 || ngrams.offsets[h] + ngrams.sizes[h] > table.dims[1] as u64 {
                return Err("an n-gram hashes to a row the table does not have".into());
            }
        }
        Ok(Some(ngrams))
    }

    /// Rows of the table a token hashes to.
    fn rows(&self) -> usize {
        (self.size - 1) * self.heads
    }

    /// Activations of what a token reads from the table.
    fn width(&self) -> usize {
        self.rows() * self.row
    }

    /// Tokens before one that the convolution reaches back over: it takes
    /// every `size`-th.
    fn reach(&self) -> usize {
        (self.kernel - 1) * self.size
    }

    /// The rows of the table `token` hashes to after `before`, the tokens
    /// ahead of it, the latest last: for each length of n-gram from two
    /// up, the product of each of its tokens with the multiplier for how
    /// far back it is, combined by exclusive or, picks a row of each of
    /// the length's parts of the table. A token before the text began, or
    /// before the one that ended the last text, counts as that ending
    /// token.
    fn hash(&self, before: &[u32], token: u32, out: &mut [usize]) {
        let mut tokens = vec![token as u64; self.size];
        let mut cut = false;
        for (back, slot) in tokens.iter_mut().enumerate().skip(1) {
            let token = before.len().checked_sub(back).map(|i| before[i]);
            cut = cut || token.is_none_or(|t| t == self.end);
            *slot = token.filter(|_| !cut).unwrap_or(self.end) as u64;
        }
        for n in 2..=self.size {
            let mixed = (0..n).fold(0, |mixed, j| {
                mixed ^ tokens[j].wrapping_mul(self.multipliers[j])
            });
            for g in 0..self.heads {
                let h = (n - 2) * self.heads + g;
                out[h] = (mixed % self.sizes[h] + self.offsets[h]) as usize;
            }
        }
    }
}

/// The model, with its weights on a device, and the state of a sequence.
pub struct Model<D: Device> {
    config: Config,
    device: D,
    /// The file, kept mapped for the embedding table and the table of
    /// n-grams, which are looked up on the CPU.
    gguf: Arc<Gguf>,
    layers: Vec<Layer<D>>,
    ngrams: Option<NgramMix<D>>,
    /// The mixing of the streams the head reads.
    head_mix: Mix<D>,
    lm_head: D::Weight,
    state: State<D>,
    /// The sequences besides the one the model is running, by number, and
    /// how many key/value caches and linear layers' states a sequence has.
    parked: HashMap<usize, Sequence<D>>,
    caches: usize,
    slots: usize,
}

/// What mixes a token's streams into the row a block reads, and gives
/// each stream's share of the block's output, where one comes back.
struct Mix<D: Device> {
    norm: D::Buffer,
    down: D::Weight,
    shares: Option<D::Weight>,
    up: D::Weight,
}

struct Layer<D: Device> {
    attn_mix: Mix<D>,
    mixer: Mixer<D>,
    ffn_mix: Mix<D>,
    router: D::Weight,
    /// The experts' matrices, all of each kind as one.
    gate: D::Weight,
    up: D::Weight,
    down: D::Weight,
    /// The expert every token goes through, and its gate, a matrix of one
    /// row.
    shared_gate: D::Weight,
    shared_up: D::Weight,
    shared_down: D::Weight,
    shared_logit: D::Weight,
}

/// What mixes the tokens in a layer.
enum Mixer<D: Device> {
    Attention {
        q: D::Weight,
        /// The output gate, projected alongside the query.
        gate: D::Weight,
        k: D::Weight,
        v: D::Weight,
        o: D::Weight,
        q_norm: D::Buffer,
        k_norm: D::Buffer,
        /// Which key/value cache is the layer's.
        cache: usize,
        /// What picks the positions attended over, if the layer picks.
        indexer: Option<Indexer<D>>,
    },
    Linear {
        qkv: D::Weight,
        /// The output gate.
        z: D::Weight,
        /// The decay and forget projections, `alpha` then `beta`.
        ab: D::Weight,
        /// The convolution taps, four per channel.
        conv: D::Buffer,
        /// `a` for each value head, then `dt_bias` for each.
        decay: D::Buffer,
        norm: D::Buffer,
        out: D::Weight,
        /// Which recurrent state is the layer's.
        slot: usize,
    },
}

/// The projections to a full attention layer's indexer query and key, and
/// the weights each is normalized by, which the host does.
struct Indexer<D: Device> {
    q: D::Weight,
    k: D::Weight,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// What mixes the table of n-grams into the residual.
struct NgramMix<D: Device> {
    key: D::Weight,
    value: D::Weight,
    /// The norms of the keys, of the residual, and of the convolution's
    /// input.
    norms: [D::Buffer; 3],
    taps: D::Buffer,
}

impl<D: Device> Model<D> {
    /// Loads the model from its GGUF file, uploading its weights to
    /// `device`, with state for sequences of up to `max_len` tokens, which
    /// may not be more than the model was trained for, and reporting how
    /// many of its tensors are loaded, out of how many, as it goes.
    pub fn load(
        gguf: Arc<Gguf>,
        device: D,
        max_len: usize,
        on_progress: impl FnMut(usize, usize),
    ) -> Result<Self> {
        let config = Config::load(&gguf)?;
        // Past the positions the model was trained on, its attention
        // degrades.
        if max_len == 0 || max_len > config.context_length {
            return Err(format!(
                "a context of {max_len} tokens is outside the 1 to {} the model was trained for",
                config.context_length
            )
            .into());
        }
        let c = &config;
        let total = (0..c.layers)
            .map(|i| match (c.linear[i], &c.index) {
                (true, _) => 23,
                (false, None) => 23,
                (false, Some(_)) => 25,
            })
            .sum::<usize>()
            + 4
            + if c.ngrams.is_some() { 6 } else { 0 };
        let mut l = Loader {
            device: &device,
            gguf: &gguf,
            done: 0,
            total,
            on_progress,
        };
        let mut layers = Vec::with_capacity(c.layers);
        let (mut caches, mut slots) = (0, 0);
        for i in 0..c.layers {
            layers.push(load_layer(&mut l, c, i, &mut caches, &mut slots)?);
        }
        let ngrams = match &c.ngrams {
            Some(n) => Some(load_ngrams(&mut l, c, n)?),
            None => None,
        };
        let head_mix = load_mix(&mut l, c, "output_hc", false)?;
        let lm_head = l.weight("output.weight")?;

        let state = State::new(&config, &device, max_len, caches, slots);
        Ok(Self {
            config,
            device,
            gguf,
            layers,
            ngrams,
            head_mix,
            lm_head,
            state,
            parked: HashMap::new(),
            caches,
            slots,
        })
    }

    /// Runs a batch of tokens, the first at position `pos`, and returns the
    /// logits after the last, if they are `wanted`: a batch that another
    /// follows has no use for them.
    fn forward_batch(&mut self, tokens: &[u32], pos: usize, wanted: bool) -> Vec<f32> {
        let p = Pass {
            c: &self.config,
            d: &self.device,
            gguf: &self.gguf,
        };
        let (c, d) = (p.c, p.d);
        let s = &mut self.state;
        let n = tokens.len();
        s.batch(d, n);
        p.embed(&mut s.x, tokens);
        for (i, layer) in self.layers.iter().enumerate() {
            if let (Some(mix), Some(ngrams)) = (&self.ngrams, &c.ngrams)
                && ngrams.layer == i
            {
                p.ngrams(s, mix, ngrams, tokens);
            }
            p.layer(s, layer, n, pos);
        }
        s.seq.parity = !s.seq.parity;
        s.seq.len = pos + n;
        // The tokens an n-gram of the next batch reaches back over.
        let keep = c.ngrams.as_ref().map_or(0, |ngrams| ngrams.size - 1);
        s.seq.recent.extend_from_slice(tokens);
        let from = s.seq.recent.len().saturating_sub(keep);
        s.seq.recent.drain(..from);
        if !wanted {
            return p.finish(&mut s.out);
        }
        // Only the last token's logits are wanted: its streams are mixed
        // for the head, which is the model's output norm.
        d.copy(&mut s.last, 0, &s.x, (n - 1) * c.width(), c.width());
        s.batch(d, 1);
        p.mix(&mut s.m, &s.last, &self.head_mix);
        d.matmul(&mut s.logits, &self.lm_head, &s.m.mixed);
        d.read(&s.logits)
    }
}

/// What a pass through the model has at hand: the configuration, the
/// device, and the file for the tables looked up on the host.
struct Pass<'a, D: Device> {
    c: &'a Config,
    d: &'a D,
    gguf: &'a Gguf,
}

impl<'a, D: Device> Pass<'a, D> {
    /// Waits for a batch whose logits are not wanted, by reading an
    /// activation of `scratch` back, and returns no logits: a batch is a
    /// submission of its own to the device, not the start of the next's.
    fn finish(&self, scratch: &mut D::Buffer) -> Vec<f32> {
        self.d.resize(scratch, 1);
        self.d.read(scratch);
        Vec::new()
    }

    /// Writes the embeddings of `tokens` into `out`, looked up on the CPU:
    /// every stream of a token's residual starts as its embedding.
    fn embed(&self, out: &mut D::Buffer, tokens: &[u32]) {
        let c = self.c;
        let mut x = vec![0.0; tokens.len() * c.width()];
        for (x, &token) in x.chunks_exact_mut(c.width()).zip(tokens) {
            let (first, rest) = x.split_at_mut(c.hidden);
            self.gguf
                .row("token_embd.weight", token as usize, first)
                .expect("checked at load");
            for stream in rest.chunks_exact_mut(c.hidden) {
                stream.copy_from_slice(first);
            }
        }
        self.d.write(out, &x);
    }

    /// Mixes what the table of n-grams holds for `tokens` into the
    /// residual in `s.x`: the rows each token hashes to are read from the
    /// file, side by side, and projected to a key for each stream and to
    /// one value.
    fn ngrams(&self, s: &mut State<D>, mix: &NgramMix<D>, ngrams: &Ngrams, tokens: &[u32]) {
        let (c, d) = (self.c, self.d);
        // Each token is hashed with the ones before it, which for the
        // first of a batch are the last of the batch before.
        let mut history = s.seq.recent.clone();
        history.extend_from_slice(tokens);
        let first = history.len() - tokens.len();
        let mut rows = vec![0; tokens.len() * ngrams.rows()];
        for (t, rows) in rows.chunks_exact_mut(ngrams.rows()).enumerate() {
            ngrams.hash(&history[..first + t], tokens[t], rows);
        }
        // The rows are wherever in a table of gigabytes their hashes put
        // them: read together, they wait on the disk together.
        let gguf = self.gguf;
        let mut read = vec![0.0; rows.len() * ngrams.row];
        read.par_chunks_exact_mut(ngrams.row)
            .zip(&rows)
            .for_each(|(out, &row)| {
                gguf.row(NGRAM_TABLE, row, out).expect("checked at load");
            });
        d.write(&mut s.read, &read);
        d.matmul(&mut s.m.gates, &mix.key, &s.read);
        d.matmul(&mut s.out, &mix.value, &s.read);
        let state = s
            .seq
            .ngram_state
            .as_mut()
            .expect("allocated with the table");
        d.ngram_mix(
            &mut s.x,
            &s.m.gates,
            &s.out,
            [&mix.norms[0], &mix.norms[1], &mix.norms[2]],
            &mix.taps,
            state,
            c.hidden,
            ngrams.size,
            c.eps,
        );
    }

    /// Runs `n` tokens, the first at position `pos`, through a layer: from
    /// the residual in `s.x` and back into it.
    fn layer(&self, s: &mut State<D>, layer: &Layer<D>, n: usize, pos: usize) {
        let (c, d) = (self.c, self.d);
        let eps = c.eps;
        let kv_dim = c.kv_heads * c.head_dim;
        // The token mixer reads the streams mixed, and its result goes
        // back into each of them.
        self.mix(&mut s.m, &s.x, &layer.attn_mix);
        match &layer.mixer {
            Mixer::Attention {
                q,
                gate,
                k,
                v,
                o,
                q_norm,
                k_norm,
                cache,
                indexer,
            } => {
                let q_dim = c.heads * c.head_dim;
                d.resize(&mut s.q, n * q_dim);
                d.resize(&mut s.k, n * kv_dim);
                d.resize(&mut s.v, n * kv_dim);
                d.resize(&mut s.att, n * q_dim);
                d.matmul(&mut s.q, q, &s.m.mixed);
                d.matmul(&mut s.gate, gate, &s.m.mixed);
                d.matmul(&mut s.k, k, &s.m.mixed);
                d.matmul(&mut s.v, v, &s.m.mixed);
                d.rmsnorm(&mut s.q, q_norm, eps);
                d.rmsnorm(&mut s.k, k_norm, eps);
                d.rope(&mut s.q, &s.rope, pos, c.heads, c.head_dim, c.rot_dim);
                d.rope(&mut s.k, &s.rope, pos, c.kv_heads, c.head_dim, c.rot_dim);
                d.store(&mut s.seq.k_cache[*cache], pos * kv_dim, &s.k);
                d.store(&mut s.seq.v_cache[*cache], pos * kv_dim, &s.v);
                let picked = match (indexer, &c.index) {
                    (Some(indexer), Some(ix)) => self.pick(s, indexer, ix, *cache, n, pos),
                    _ => None,
                };
                let (keys, values) = (&s.seq.k_cache[*cache], &s.seq.v_cache[*cache]);
                match picked {
                    Some(block) => d.attention_blocks(
                        &mut s.att, &s.q, keys, values, &s.picked, pos, c.heads, c.head_dim,
                        c.kv_heads, block,
                    ),
                    None => d.attention(
                        &mut s.att, &s.q, keys, values, pos, c.heads, c.head_dim, c.kv_heads,
                    ),
                }
                d.sigmoid_mul(&mut s.att, &s.gate);
                d.matmul(&mut s.out, o, &s.att);
            }
            Mixer::Linear {
                qkv,
                z,
                ab,
                conv,
                decay,
                norm,
                out,
                slot,
            } => {
                let (k_dim, v_dim) = (c.k_dim(), c.v_dim());
                d.resize(&mut s.q, n * k_dim);
                d.resize(&mut s.k, n * k_dim);
                d.resize(&mut s.v, n * v_dim);
                d.resize(&mut s.att, n * v_dim);
                d.matmul(&mut s.qkv, qkv, &s.m.mixed);
                d.matmul(&mut s.z, z, &s.m.mixed);
                d.matmul(&mut s.ab, ab, &s.m.mixed);
                // The convolution reads the tokens before the batch from
                // one state buffer and leaves the ones after it in the
                // other.
                let [a, b] = &mut s.seq.conv_state[*slot];
                let (state, state_out) = if s.seq.parity { (&*a, b) } else { (&*b, a) };
                d.conv(&mut s.q, &mut s.k, &mut s.v, state_out, &s.qkv, state, conv);
                d.l2norm(&mut s.q, c.state_dim, eps);
                d.l2norm(&mut s.k, c.state_dim, eps);
                d.delta_net(
                    &mut s.att,
                    &s.q,
                    &s.k,
                    &s.v,
                    &s.ab,
                    decay,
                    &mut s.seq.ssm_state[*slot],
                    c.k_heads,
                    c.v_heads,
                    c.state_dim,
                );
                // Where Qwen3.5 gates the output by the SiLU of `z`, this
                // gates it by the sigmoid.
                d.rmsnorm(&mut s.att, norm, eps);
                d.sigmoid_mul(&mut s.att, &s.z);
                d.matmul(&mut s.out, out, &s.att);
            }
        }
        self.share(&mut s.x, &s.out, &s.m);

        // The experts, likewise: the ones the router picks for each token,
        // and the one every token goes through.
        self.mix(&mut s.m, &s.x, &layer.ffn_mix);
        let k = c.experts_used;
        d.matmul(&mut s.router, &layer.router, &s.m.mixed);
        d.route_softmax(&mut s.ids, &mut s.shares, &s.router, k);
        d.expert_matmul(&mut s.e_gate, &layer.gate, &s.ones, &s.m.mixed, &s.ids, k);
        d.expert_matmul(&mut s.e_up, &layer.up, &s.ones, &s.m.mixed, &s.ids, k);
        d.silu_mul(&mut s.e_gate, &s.e_up);
        d.expert_matmul(&mut s.e_down, &layer.down, &s.ones, &s.e_gate, &s.ids, k);
        d.weighted_sum(&mut s.out, &s.e_down, &s.shares);
        d.swiglu(
            &mut s.s_up,
            &layer.shared_gate,
            &layer.shared_up,
            &s.m.mixed,
            &mut s.s_gate,
        );
        d.matmul(&mut s.shared, &layer.shared_down, &s.s_up);
        d.matmul(&mut s.s_logit, &layer.shared_logit, &s.m.mixed);
        d.sigmoid_scale_rows(&mut s.shared, &s.s_logit);
        d.add(&mut s.out, &s.shared);
        self.share(&mut s.x, &s.out, &s.m);
    }

    /// Mixes the streams of each token's row of `x` into the row a block
    /// reads, in `m.mixed`, and leaves in `m.shares` what gives each
    /// stream's share of the block's output. The streams are normalized;
    /// all of them together go down to a few dimensions, through SiLU, and
    /// back up to a gate for every element of every stream; and the row is
    /// the mean of the streams, each gated.
    fn mix(&self, m: &mut Mixing<D>, x: &D::Buffer, mix: &Mix<D>) {
        let (c, d) = (self.c, self.d);
        let scale = 1.0 / c.streams as f32;
        d.norm_streams(&mut m.normed, x, &mix.norm, c.hidden, c.eps);
        d.matmul(&mut m.down, &mix.down, &m.normed);
        if let Some(shares) = &mix.shares {
            d.matmul(&mut m.shares, shares, &m.normed);
        }
        d.silu_scaled(&mut m.down, scale);
        d.matmul(&mut m.gates, &mix.up, &m.down);
        d.mix_streams(&mut m.mixed, &m.normed, &m.gates, c.hidden);
    }

    /// Adds a block's output to every stream of the residual, each taking
    /// the share of it the mixing ahead of the block worked out.
    fn share(&self, x: &mut D::Buffer, out: &D::Buffer, m: &Mixing<D>) {
        let c = self.c;
        self.d
            .add_to_streams(x, out, &m.shares, c.streams, 1.0 / c.streams as f32);
    }

    /// Takes the batch's indexer keys into the sequence's, and picks the
    /// blocks each token attends over into `s.picked`, a row per token:
    /// returns how many positions a block is, or nothing where every token
    /// of the batch attends over every block there is, as plain attention
    /// does.
    fn pick(
        &self,
        s: &mut State<D>,
        indexer: &Indexer<D>,
        ix: &Indexing,
        cache: usize,
        n: usize,
        pos: usize,
    ) -> Option<usize> {
        let (c, d) = (self.c, self.d);
        d.matmul(&mut s.index_k, &indexer.k, &s.m.mixed);
        let keys = d.read(&s.index_k);
        let index = &mut s.seq.index[cache];
        debug_assert_eq!(index.blocks(ix), pos / ix.block);
        // A block's key is the mean of its positions' keys, normalized and
        // then rotated to the position of its first.
        for (t, key) in keys.chunks_exact(ix.dim).enumerate() {
            index.tail.extend_from_slice(key);
            if index.tail.len() < ix.block * ix.dim {
                continue;
            }
            let mut mean = vec![0.0; ix.dim];
            for key in index.tail.chunks_exact(ix.dim) {
                for (m, k) in mean.iter_mut().zip(key) {
                    *m += k / ix.block as f32;
                }
            }
            rmsnorm(&mut mean, &indexer.k_norm, c.eps);
            rotate(&mut mean, pos + t + 1 - ix.block, &s.freqs);
            index.pooled.extend(mean);
            index.tail.clear();
        }
        if (pos + n) / ix.block <= ix.most {
            return None;
        }
        // A token sees the blocks that end at or before it, and attends
        // over those its query scores highest: the sum over the query's
        // heads of each one's dot product with the block's key, where that
        // is positive.
        d.matmul(&mut s.index_q, &indexer.q, &s.m.mixed);
        let mut queries = d.read(&s.index_q);
        let scale = 1.0 / (ix.dim as f32).sqrt();
        let (freqs, pooled, q_norm, eps) = (&s.freqs, &index.pooled, &indexer.q_norm, c.eps);
        let mut picked = vec![-1.0; n * ix.most];
        picked
            .par_chunks_exact_mut(ix.most)
            .zip(queries.par_chunks_exact_mut(ix.heads * ix.dim))
            .enumerate()
            .for_each(|(t, (picked, query))| {
                let at = pos + t;
                for head in query.chunks_exact_mut(ix.dim) {
                    rmsnorm(head, q_norm, eps);
                    rotate(head, at, freqs);
                }
                let visible = (at + 1) / ix.block;
                let scores: Vec<f32> = pooled[..visible * ix.dim]
                    .chunks_exact(ix.dim)
                    .map(|key| {
                        let score: f32 = query
                            .chunks_exact(ix.dim)
                            .map(|head| dot(head, key).max(0.0))
                            .sum();
                        score * scale
                    })
                    .collect();
                // The highest scores, the earlier block of two the same.
                let mut order: Vec<usize> = (0..visible).collect();
                if visible > ix.most {
                    order.select_nth_unstable_by(ix.most - 1, |&a, &b| {
                        scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
                    });
                }
                for (picked, &block) in picked.iter_mut().zip(&order) {
                    *picked = block as f32;
                }
            });
        d.write(&mut s.picked, &picked);
        Some(ix.block)
    }
}

/// Normalizes a row by its root mean square, then scales it by `weight`.
fn rmsnorm(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean_square = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean_square + eps).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v *= scale * w;
    }
}

/// Rotates the first elements of a head to encode position `pos`, as
/// [`Device::rope`] does, a pair of them for each of `freqs`.
fn rotate(head: &mut [f32], pos: usize, freqs: &[f32]) {
    let half = freqs.len();
    for (i, &freq) in freqs.iter().enumerate() {
        let (sin, cos) = (pos as f32 * freq).sin_cos();
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * cos - b * sin;
        head[i + half] = b * cos + a * sin;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    for (a, b) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            acc[i] += a[i] * b[i];
        }
    }
    let done = a.len() / 8 * 8;
    let rest: f32 = a[done..].iter().zip(&b[done..]).map(|(a, b)| a * b).sum();
    acc.iter().sum::<f32>() + rest
}

/// Uploads the weights, counting them off.
struct Loader<'a, D: Device, F: FnMut(usize, usize)> {
    device: &'a D,
    gguf: &'a Gguf,
    done: usize,
    total: usize,
    on_progress: F,
}

impl<D: Device, F: FnMut(usize, usize)> Loader<'_, D, F> {
    fn tick(&mut self) {
        self.done += 1;
        (self.on_progress)(self.done, self.total);
    }

    /// Uploads the named matrix, which is `rows` by `cols`.
    fn sized(&mut self, name: &str, rows: usize, cols: usize) -> Result<D::Weight> {
        let tensor = self.matrix(name, rows, cols)?;
        Ok(self.upload(tensor))
    }

    /// Uploads the named matrix.
    fn weight(&mut self, name: &str) -> Result<D::Weight> {
        let tensor = self.gguf.matrix(name)?;
        Ok(self.upload(tensor))
    }

    /// The named matrix, which is `rows` by `cols`.
    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Tensor> {
        let tensor = self.gguf.matrix(name)?;
        if tensor.shape() != [rows, cols] {
            return Err(format!("{name} is not {rows} by {cols}").into());
        }
        Ok(tensor)
    }

    /// Uploads a matrix.
    fn upload(&mut self, tensor: Tensor) -> D::Weight {
        let w = self.device.upload(tensor);
        self.tick();
        w
    }

    /// The named vector on the device, which is `len` long.
    fn vector(&mut self, name: &str, len: usize) -> Result<D::Buffer> {
        let values = self.floats(name, len)?;
        Ok(self.buffer(values))
    }

    /// The named tensor's values, f32 or f16 in the file, `len` of them.
    fn floats(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let info = self.gguf.info(name)?;
        let values: Vec<f32> = match info.dtype {
            gguf::F32 => self.gguf.f32s(name)?,
            gguf::F16 => self
                .gguf
                .bytes(name)?
                .chunks_exact(2)
                .map(|b| from_f16(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            other => return Err(format!("{name} is of type {other}, not floats").into()),
        };
        if values.len() != len {
            return Err(format!("{name} is not {len} long").into());
        }
        Ok(values)
    }

    fn buffer(&mut self, values: Vec<f32>) -> D::Buffer {
        let mut buf = self.device.alloc(values.len());
        self.device.write(&mut buf, &values);
        self.tick();
        buf
    }

    /// The matrices of a layer's experts, a matrix of `rows` by `cols`
    /// each, as the file has them.
    fn experts(
        &mut self,
        name: &str,
        experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<D::Weight> {
        let (tensor, count) = self.gguf.experts(name)?;
        if count != experts || tensor.shape() != [experts * rows, cols] {
            return Err(format!("{name} is not {experts} matrices of {rows} by {cols}").into());
        }
        if matches!(tensor, Tensor::Packed { .. }) && !self.device.takes_packed() {
            return Err(format!(
                "{} does not run weights packed as the model's experts are in its file",
                self.device.name()
            )
            .into());
        }
        if matches!(tensor, Tensor::Nvfp4 { .. }) && !self.device.takes_nvfp4() {
            return Err(format!(
                "{} does not run weights in NVFP4, which the model's experts are in",
                self.device.name()
            )
            .into());
        }
        Ok(self.upload(tensor))
    }
}

/// Loads layer `i`, full attention or linear, giving it the next key/value
/// cache or recurrent state.
fn load_layer<D: Device, F: FnMut(usize, usize)>(
    l: &mut Loader<'_, D, F>,
    c: &Config,
    i: usize,
    caches: &mut usize,
    slots: &mut usize,
) -> Result<Layer<D>> {
    let p = format!("blk.{i}");
    let attn_mix = load_mix(l, c, &format!("{p}.hc_attn"), true)?;
    let mixer = if c.linear[i] {
        load_linear(l, c, &p, slots)?
    } else {
        load_attention(l, c, &p, caches)?
    };
    let ffn_mix = load_mix(l, c, &format!("{p}.hc_ffn"), true)?;
    let (experts, width) = (c.experts, c.expert_width);
    // The gate of the expert every token goes through is one row.
    let logit = l.floats(&format!("{p}.ffn_gate_inp_shexp.weight"), c.hidden)?;
    let logit = Tensor::Bf16 {
        shape: vec![1, c.hidden],
        data: logit.iter().map(|&v| to_bf16(v)).collect(),
    };
    Ok(Layer {
        attn_mix,
        mixer,
        ffn_mix,
        router: l.sized(&format!("{p}.ffn_gate_inp.weight"), experts, c.hidden)?,
        gate: l.experts(
            &format!("{p}.ffn_gate_exps.weight"),
            experts,
            width,
            c.hidden,
        )?,
        up: l.experts(&format!("{p}.ffn_up_exps.weight"), experts, width, c.hidden)?,
        down: l.experts(
            &format!("{p}.ffn_down_exps.weight"),
            experts,
            c.hidden,
            width,
        )?,
        shared_gate: l.sized(
            &format!("{p}.ffn_gate_shexp.weight"),
            c.shared_width,
            c.hidden,
        )?,
        shared_up: l.sized(
            &format!("{p}.ffn_up_shexp.weight"),
            c.shared_width,
            c.hidden,
        )?,
        shared_down: l.sized(
            &format!("{p}.ffn_down_shexp.weight"),
            c.hidden,
            c.shared_width,
        )?,
        shared_logit: l.upload(logit),
    })
}

/// Loads the mixing of the streams whose tensors' names start with
/// `prefix`. The file has the projection down and, where a block's output
/// comes back, the one that gives the streams' shares of it, as one
/// matrix, the shares' rows last: they are parted.
fn load_mix<D: Device, F: FnMut(usize, usize)>(
    l: &mut Loader<'_, D, F>,
    c: &Config,
    prefix: &str,
    shares: bool,
) -> Result<Mix<D>> {
    let norm = l.vector(&format!("{prefix}_norm.weight"), c.width())?;
    let (down, shares) = if shares {
        let name = format!("{prefix}_down_inject.weight");
        let both = l.matrix(&name, c.mix_rank + c.streams, c.width())?;
        let down: Vec<usize> = (0..c.mix_rank).collect();
        let shares: Vec<usize> = (c.mix_rank..c.mix_rank + c.streams).collect();
        (
            l.upload(both.select_rows(&down)),
            Some(l.upload(both.select_rows(&shares))),
        )
    } else {
        let name = format!("{prefix}_down.weight");
        (l.sized(&name, c.mix_rank, c.width())?, None)
    };
    Ok(Mix {
        norm,
        down,
        shares,
        up: l.sized(&format!("{prefix}_up.weight"), c.width(), c.mix_rank)?,
    })
}

/// Loads the full attention of the layer whose tensors' names start with
/// `p`, giving it the next key/value cache.
fn load_attention<D: Device, F: FnMut(usize, usize)>(
    l: &mut Loader<'_, D, F>,
    c: &Config,
    p: &str,
    caches: &mut usize,
) -> Result<Mixer<D>> {
    let (q_dim, kv_dim) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
    // The query projection puts each head's gate after its query: the
    // rows are split into two matrices.
    let both = l.matrix(&format!("{p}.attn_q.weight"), 2 * q_dim, c.hidden)?;
    let rows = |first: usize| -> Vec<usize> {
        (0..c.heads)
            .flat_map(|h| (0..c.head_dim).map(move |i| (2 * h + first) * c.head_dim + i))
            .collect()
    };
    let q = l.upload(both.select_rows(&rows(0)));
    let gate = l.upload(both.select_rows(&rows(1)));
    let indexer = match &c.index {
        Some(ix) => Some(Indexer {
            q: l.sized(
                &format!("{p}.indexer.q_proj.weight"),
                ix.heads * ix.dim,
                c.hidden,
            )?,
            k: l.sized(&format!("{p}.indexer.k_proj.weight"), ix.dim, c.hidden)?,
            q_norm: l.floats(&format!("{p}.indexer.q_norm.weight"), ix.dim)?,
            k_norm: l.floats(&format!("{p}.indexer.k_norm.weight"), ix.dim)?,
        }),
        None => None,
    };
    *caches += 1;
    Ok(Mixer::Attention {
        q,
        gate,
        k: l.sized(&format!("{p}.attn_k.weight"), kv_dim, c.hidden)?,
        v: l.sized(&format!("{p}.attn_v.weight"), kv_dim, c.hidden)?,
        o: l.sized(&format!("{p}.attn_output.weight"), c.hidden, q_dim)?,
        q_norm: l.vector(&format!("{p}.attn_q_norm.weight"), c.head_dim)?,
        k_norm: l.vector(&format!("{p}.attn_k_norm.weight"), c.head_dim)?,
        cache: *caches - 1,
        indexer,
    })
}

/// Loads the linear attention of the layer whose tensors' names start
/// with `p`, giving it the next recurrent state. The file has the
/// projection to the queries, keys and values and the one to the output
/// gate as one matrix, the gate's rows last, and likewise the forget and
/// decay projections, `beta` then `alpha`: they are parted, with the
/// value heads, and everything per value head, put back into the
/// checkpoint's order.
fn load_linear<D: Device, F: FnMut(usize, usize)>(
    l: &mut Loader<'_, D, F>,
    c: &Config,
    p: &str,
    slots: &mut usize,
) -> Result<Mixer<D>> {
    let g = l.gguf;
    let (k_dim, v_dim) = (c.k_dim(), c.v_dim());
    let heads = untiled(c.k_heads, c.v_heads, c.state_dim);
    let name = format!("{p}.attn_qkv_gate.weight");
    let both = l.matrix(&name, 2 * k_dim + 2 * v_dim, c.hidden)?;
    let qkv: Vec<usize> = (0..2 * k_dim)
        .chain(heads.iter().map(|&r| 2 * k_dim + r))
        .collect();
    let z: Vec<usize> = heads.iter().map(|&r| 2 * k_dim + v_dim + r).collect();
    let qkv = l.upload(both.select_rows(&qkv));
    let z = l.upload(both.select_rows(&z));
    let per_head = untiled(c.k_heads, c.v_heads, 1);
    let name = format!("{p}.ssm_beta_alpha.weight");
    let both = l.matrix(&name, 2 * c.v_heads, c.hidden)?;
    let ab: Vec<usize> = per_head
        .iter()
        .map(|&r| c.v_heads + r)
        .chain(per_head.iter().copied())
        .collect();
    let ab = l.upload(both.select_rows(&ab));
    let channels = 2 * k_dim + v_dim;
    let mut conv = l.floats(&format!("{p}.ssm_conv1d.weight"), channels * CONV_KERNEL)?;
    let v = 2 * k_dim * CONV_KERNEL;
    let grouped = untile(&conv[v..], c.k_heads, c.v_heads, c.state_dim * CONV_KERNEL);
    conv[v..].copy_from_slice(&grouped);
    let conv = l.buffer(conv);
    let mut decay = untile(&g.f32s(&format!("{p}.ssm_a"))?, c.k_heads, c.v_heads, 1);
    decay.extend(untile(
        &g.f32s(&format!("{p}.ssm_dt.bias"))?,
        c.k_heads,
        c.v_heads,
        1,
    ));
    let decay = l.buffer(decay);
    let norm = l.vector(&format!("{p}.ssm_norm.weight"), c.state_dim)?;
    // The output projection takes the value heads' outputs in the tiled
    // order: its columns are put back into the checkpoint's too.
    let out = l.matrix(&format!("{p}.ssm_out.weight"), c.hidden, v_dim)?;
    let out = l.upload(out.select_column_groups(c.state_dim, &per_head));
    *slots += 1;
    Ok(Mixer::Linear {
        qkv,
        z,
        ab,
        conv,
        decay,
        norm,
        out,
        slot: *slots - 1,
    })
}

/// The elements of `n_v` heads of `per_head` elements each, in the
/// checkpoint's grouped order, where head `h` shares key head
/// `h / (n_v / n_k)`, as indices into the tiled order llama.cpp keeps the
/// value heads in, where head `j` shares key head `j % n_k`.
fn untiled(n_k: usize, n_v: usize, per_head: usize) -> Vec<usize> {
    let rep = n_v / n_k;
    (0..n_v)
        .flat_map(|h| {
            let j = (h % rep) * n_k + h / rep;
            (0..per_head).map(move |i| j * per_head + i)
        })
        .collect()
}

/// Reorders `n_v` heads of `per_head` elements each from the tiled order
/// into the checkpoint's grouped order, as [`untiled`] says.
fn untile<T: Clone>(data: &[T], n_k: usize, n_v: usize, per_head: usize) -> Vec<T> {
    assert_eq!(data.len(), n_v * per_head);
    untiled(n_k, n_v, per_head)
        .into_iter()
        .map(|i| data[i].clone())
        .collect()
}

/// Loads what mixes the table of n-grams in.
fn load_ngrams<D: Device, F: FnMut(usize, usize)>(
    l: &mut Loader<'_, D, F>,
    c: &Config,
    ngrams: &Ngrams,
) -> Result<NgramMix<D>> {
    let p = format!("blk.{}", ngrams.layer);
    let width = c.width();
    Ok(NgramMix {
        key: l.sized(&format!("{p}.ple_key.weight"), width, ngrams.width())?,
        value: l.sized(&format!("{p}.ple_value.weight"), c.hidden, ngrams.width())?,
        norms: [
            l.vector(&format!("{p}.ple_norm_key.weight"), width)?,
            l.vector(&format!("{p}.ple_norm_query.weight"), width)?,
            l.vector(&format!("{p}.ple_norm_conv.weight"), width)?,
        ],
        taps: l.vector(&format!("{p}.ple_conv1d.weight"), width * ngrams.kernel)?,
    })
}

/// The first bytes of a saved state, and its layout's version.
const STATE_MAGIC: &[u8; 8] = b"dwimstq4";
const STATE_VERSION: u32 = 1;

impl<D: Device> LanguageModel for Model<D> {
    /// The state after `len` positions, which is where the sequence is: a
    /// header of the layout's version and the model's dimensions, then
    /// each attention layer's keys and values for the positions as the
    /// caches hold them, each linear layer's convolution state and
    /// recurrent state, the n-grams' convolution state, each attention
    /// layer's indexer keys, and the last tokens.
    fn save(&self, len: usize) -> Option<Vec<u8>> {
        let (c, d, s) = (&self.config, &self.device, &self.state);
        if len != s.seq.len {
            return None;
        }
        let kv_dim = c.kv_heads * c.head_dim;
        let mut out = Vec::new();
        out.extend_from_slice(STATE_MAGIC);
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        for value in self.layout(len) {
            out.extend_from_slice(&(value as u64).to_le_bytes());
        }
        for cache in s.seq.k_cache.iter().chain(&s.seq.v_cache) {
            out.extend(d.read_cache(cache, len * kv_dim));
        }
        let mut floats = |values: &[f32]| out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        for slot in 0..s.seq.ssm_state.len() {
            // The convolution reads the batch before from one buffer of the
            // pair or the other, by the parity.
            let conv = &s.seq.conv_state[slot][if s.seq.parity { 0 } else { 1 }];
            floats(&d.read(conv));
            floats(&d.read(&s.seq.ssm_state[slot]));
        }
        if let Some(state) = &s.seq.ngram_state {
            floats(&d.read(state));
        }
        for index in &s.seq.index {
            floats(&index.pooled);
            floats(&index.tail);
        }
        for token in &s.seq.recent {
            out.extend_from_slice(&token.to_le_bytes());
        }
        Some(out)
    }

    fn restore(&mut self, state: &[u8]) -> Result<usize> {
        let mut at = 0;
        let mut take = |n: usize| -> Result<&[u8]> {
            let bytes = state
                .get(at..at + n)
                .ok_or("the saved state is cut short")?;
            at += n;
            Ok(bytes)
        };
        if take(8)? != STATE_MAGIC {
            return Err("not a saved state".into());
        }
        if u32::from_le_bytes(take(4)?.try_into()?) != STATE_VERSION {
            return Err("a saved state of another version".into());
        }
        let mut header = [0; LAYOUT];
        for value in &mut header {
            *value = u64::from_le_bytes(take(8)?.try_into()?) as usize;
        }
        let len = header[0];
        if header != self.layout(len) {
            return Err("a saved state of another model".into());
        }
        let (c, d, s) = (&self.config, &self.device, &mut self.state);
        let kv_dim = c.kv_heads * c.head_dim;
        if len > s.seq.max_len {
            return Err(
                format!("a saved state of {len} tokens does not fit in the context").into(),
            );
        }
        for cache in s.seq.k_cache.iter_mut().chain(&mut s.seq.v_cache) {
            d.write_cache(cache, take(cache_bytes(len * kv_dim))?);
        }
        let mut floats = |n: usize| -> Result<Vec<f32>> {
            Ok(take(n * 4)?
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        };
        for slot in 0..s.seq.ssm_state.len() {
            let [conv, _] = &mut s.seq.conv_state[slot];
            d.write(conv, &floats(c.conv_width())?);
            d.write(&mut s.seq.ssm_state[slot], &floats(c.ssm_width())?);
        }
        s.seq.parity = true;
        if let (Some(state), Some(ngrams)) = (&mut s.seq.ngram_state, &c.ngrams) {
            d.write(state, &floats(ngrams.reach() * c.width())?);
        }
        if let Some(ix) = &c.index {
            for index in &mut s.seq.index {
                index.pooled = floats(len / ix.block * ix.dim)?;
                index.tail = floats(len % ix.block * ix.dim)?;
            }
        }
        let recent = c.ngrams.as_ref().map_or(0, |n| n.size - 1).min(len);
        s.seq.recent = take(recent * 4)?
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        s.seq.len = len;
        if s.marked == Some(s.seq.id) {
            s.marked = None;
        }
        Ok(len)
    }

    /// Adds the tokens to the model's state. Tokens run through the model
    /// in batches of as many as the device takes at once.
    fn forward(&mut self, tokens: &[u32], pos: usize) -> Vec<f32> {
        assert!(!tokens.is_empty(), "no tokens to run");
        assert!(
            pos + tokens.len() <= self.state.seq.max_len,
            "tokens past the end of the cache"
        );
        assert_eq!(
            pos, self.state.seq.len,
            "tokens that do not follow the sequence"
        );
        let mut logits = Vec::new();
        let most = self.state.most;
        let batches = tokens.len().div_ceil(most);
        for (i, batch) in tokens.chunks(most).enumerate() {
            logits = self.forward_batch(batch, pos + i * most, i + 1 == batches);
        }
        logits
    }

    /// The model does not draft.
    fn draft(&mut self, _token: u32, _pos: usize, _k: usize) -> Vec<u32> {
        Vec::new()
    }

    fn verify(&mut self, _tokens: &[u32], _pos: usize) -> Vec<f32> {
        panic!("the model does not draft");
    }

    fn rewind(&mut self, _keep: usize) {
        panic!("the model does not draft");
    }

    /// Copies the linear layers' states and the n-grams' aside, on the
    /// device, and keeps how many blocks the indexers hold, their keys
    /// since, and the last tokens. The attention layers' caches need no
    /// copy: attention reads only the positions before the token's, so the
    /// positions after the mark are written over as the sequence goes on
    /// from it again.
    fn mark(&mut self) -> bool {
        let (c, d, s) = (&self.config, &self.device, &mut self.state);
        for slot in 0..s.seq.ssm_state.len() {
            // The convolution reads the batch before from one buffer of the
            // pair or the other, by the parity.
            let conv = &s.seq.conv_state[slot][if s.seq.parity { 0 } else { 1 }];
            d.copy(&mut s.mark.conv[slot], 0, conv, 0, c.conv_width());
            d.copy(
                &mut s.mark.ssm[slot],
                0,
                &s.seq.ssm_state[slot],
                0,
                c.ssm_width(),
            );
        }
        if let (Some(mark), Some(state), Some(ngrams)) =
            (&mut s.mark.ngrams, &s.seq.ngram_state, &c.ngrams)
        {
            d.copy(mark, 0, state, 0, ngrams.reach() * c.width());
        }
        s.mark.tails = s.seq.index.iter().map(|ix| ix.tail.clone()).collect();
        s.mark.recent = s.seq.recent.clone();
        s.mark.len = s.seq.len;
        s.marked = Some(s.seq.id);
        true
    }

    /// Copies the states back from the mark, and forgets the indexers'
    /// blocks since.
    fn rewind_to_mark(&mut self) -> Result<()> {
        let (c, d, s) = (&self.config, &self.device, &mut self.state);
        if s.marked != Some(s.seq.id) {
            return Err("no mark to rewind to".into());
        }
        for slot in 0..s.seq.ssm_state.len() {
            let [conv, _] = &mut s.seq.conv_state[slot];
            d.copy(conv, 0, &s.mark.conv[slot], 0, c.conv_width());
            d.copy(
                &mut s.seq.ssm_state[slot],
                0,
                &s.mark.ssm[slot],
                0,
                c.ssm_width(),
            );
        }
        s.seq.parity = true;
        if let (Some(mark), Some(state), Some(ngrams)) =
            (&s.mark.ngrams, &mut s.seq.ngram_state, &c.ngrams)
        {
            d.copy(state, 0, mark, 0, ngrams.reach() * c.width());
        }
        if let Some(ix) = &c.index {
            for (index, tail) in s.seq.index.iter_mut().zip(&s.mark.tails) {
                index.pooled.truncate(s.mark.len / ix.block * ix.dim);
                index.tail = tail.clone();
            }
        }
        s.seq.recent = s.mark.recent.clone();
        s.seq.len = s.mark.len;
        Ok(())
    }

    /// Zeroes the linear layers' states and the n-grams', as they were
    /// before any token, and forgets the indexers' keys and the last
    /// tokens. The attention layers' caches need no clearing: attention
    /// reads only the positions before the token's.
    fn reset(&mut self) {
        let (c, d, s) = (&self.config, &self.device, &mut self.state);
        for slot in 0..s.seq.ssm_state.len() {
            for conv in &mut s.seq.conv_state[slot] {
                d.write(conv, &vec![0.0; c.conv_width()]);
            }
            d.write(&mut s.seq.ssm_state[slot], &vec![0.0; c.ssm_width()]);
        }
        if let (Some(state), Some(ngrams)) = (&mut s.seq.ngram_state, &c.ngrams) {
            d.write(state, &vec![0.0; ngrams.reach() * c.width()]);
        }
        for index in &mut s.seq.index {
            *index = Index::default();
        }
        s.seq.recent.clear();
        s.seq.parity = false;
        s.seq.len = 0;
        if s.marked == Some(s.seq.id) {
            s.marked = None;
        }
    }

    fn max_len(&self) -> usize {
        self.state.seq.max_len
    }

    fn batch(&self) -> usize {
        self.state.most
    }

    /// Allocates another sequence of the length the first has, on the
    /// device, as before any token.
    fn add_sequence(&mut self) -> Result<usize> {
        let id = self.parked.len() + 1;
        let seq = Sequence::new(
            &self.config,
            &self.device,
            id,
            self.state.seq.max_len,
            self.caches,
            self.slots,
        );
        self.parked.insert(id, seq);
        Ok(id)
    }

    /// Swaps the sequence the model runs for another: nothing is copied.
    fn select_sequence(&mut self, id: usize) -> Result<()> {
        if self.state.seq.id == id {
            return Ok(());
        }
        let mut seq = self
            .parked
            .remove(&id)
            .ok_or_else(|| format!("no sequence {id}"))?;
        std::mem::swap(&mut self.state.seq, &mut seq);
        self.parked.insert(seq.id, seq);
        Ok(())
    }
}

/// Values in the header of a saved state.
const LAYOUT: usize = 9;

impl<D: Device> Model<D> {
    /// What a saved state of `len` positions says of itself, which a
    /// state restored must say of this model: the positions, and the
    /// sizes of everything the state holds.
    fn layout(&self, len: usize) -> [usize; LAYOUT] {
        let c = &self.config;
        let (index_dim, block) = c.index.as_ref().map_or((0, 0), |ix| (ix.dim, ix.block));
        let (reach, recent) = c
            .ngrams
            .as_ref()
            .map_or((0, 0), |n| (n.reach(), n.size - 1));
        [
            len,
            self.caches,
            self.slots,
            c.kv_heads * c.head_dim,
            c.conv_width(),
            c.ssm_width(),
            reach * c.width(),
            index_dim * 1024 + block,
            recent,
        ]
    }
}

/// Per-token buffers of the forward pass.
const PER_TOKEN: usize = 29;

/// Buffers the forward pass computes in, with room for a batch of as many
/// tokens as the device takes at once; the rotary position embedding table
/// for every position there is room for; what a mark keeps; and the
/// sequence being run.
struct State<D: Device> {
    /// Most tokens to a batch, which the per-token buffers have room for.
    most: usize,
    /// Activations per token of each per-token buffer.
    widths: [usize; PER_TOKEN],
    /// The residual: a token's streams side by side.
    x: D::Buffer,
    /// What mixing the streams computes in.
    m: Mixing<D>,
    /// A block's output, and that of the expert every token goes through.
    out: D::Buffer,
    shared: D::Buffer,
    q: D::Buffer,
    gate: D::Buffer,
    k: D::Buffer,
    v: D::Buffer,
    att: D::Buffer,
    qkv: D::Buffer,
    z: D::Buffer,
    ab: D::Buffer,
    /// The router's scores, the experts it picks and what each counts
    /// for, and the picked experts' activations.
    router: D::Buffer,
    ids: D::Buffer,
    shares: D::Buffer,
    e_gate: D::Buffer,
    e_up: D::Buffer,
    e_down: D::Buffer,
    s_up: D::Buffer,
    s_gate: D::Buffer,
    s_logit: D::Buffer,
    /// The indexer's queries and keys, and the blocks picked.
    index_q: D::Buffer,
    index_k: D::Buffer,
    picked: D::Buffer,
    /// The rows read from the table of n-grams.
    read: D::Buffer,
    /// The last token's residual, for the head.
    last: D::Buffer,
    logits: D::Buffer,
    rope: D::Buffer,
    /// A scale of one for each expert.
    ones: D::Buffer,
    /// The frequency each pair of rotated elements turns at, for the
    /// indexer's keys and queries, which the host rotates.
    freqs: Vec<f32>,
    mark: Mark<D>,
    /// Which sequence the mark is of, if one has been made. A mark is one
    /// sequence's at a time: marking another forgets it.
    marked: Option<usize>,
    /// The sequence the model is running.
    seq: Sequence<D>,
}

/// What mixing a token's streams computes in: the streams normalized,
/// their projection down, the gates back up, the row mixed, and what
/// gives each stream's share of the block's output.
struct Mixing<D: Device> {
    normed: D::Buffer,
    down: D::Buffer,
    shares: D::Buffer,
    gates: D::Buffer,
    mixed: D::Buffer,
}

/// A sequence's state as it was at a mark: the linear layers' convolution
/// and recurrent states, the n-grams' convolution state, the indexers'
/// keys since their last whole block, the last tokens, and the positions.
struct Mark<D: Device> {
    conv: Vec<D::Buffer>,
    ssm: Vec<D::Buffer>,
    ngrams: Option<D::Buffer>,
    tails: Vec<Vec<f32>>,
    recent: Vec<u32>,
    len: usize,
}

/// A sequence's own state, which the model keeps one of for each sequence
/// it runs, while the weights and the buffers it computes in are shared.
struct Sequence<D: Device> {
    id: usize,
    /// The key/value caches of the attention layers, holding every
    /// position seen so far in 8-bit blocks.
    k_cache: Vec<D::Cache>,
    v_cache: Vec<D::Cache>,
    /// Two per linear layer, the batch's inputs coming from one and its
    /// outputs going to the other, swapping every batch.
    conv_state: Vec<[D::Buffer; 2]>,
    parity: bool,
    ssm_state: Vec<D::Buffer>,
    /// The input of the n-grams' convolution for the tokens it reaches
    /// back over.
    ngram_state: Option<D::Buffer>,
    /// The indexer's keys of each attention layer.
    index: Vec<Index>,
    /// The last tokens, as many as an n-gram reaches back over.
    recent: Vec<u32>,
    /// Positions the sequence holds.
    len: usize,
    max_len: usize,
}

/// An attention layer's indexer keys, on the host: a key for every whole
/// block of positions so far, normalized and rotated, and the keys of the
/// positions since, as the layer projected them.
#[derive(Clone, Default)]
struct Index {
    pooled: Vec<f32>,
    tail: Vec<f32>,
}

impl Index {
    /// Whole blocks held.
    fn blocks(&self, ix: &Indexing) -> usize {
        self.pooled.len() / ix.dim
    }
}

impl<D: Device> State<D> {
    /// Allocates the buffers, and the first sequence, number 0, for
    /// sequences of up to `max_len` tokens.
    fn new(c: &Config, d: &D, max_len: usize, caches: usize, slots: usize) -> Self {
        let most = d.batch() * BATCHES;
        let [
            x,
            normed,
            down,
            shares_of,
            gates,
            mixed,
            out,
            shared,
            q,
            gate,
            k,
            v,
            att,
            qkv,
            z,
            ab,
            router,
            ids,
            shares,
            e_gate,
            e_up,
            e_down,
            s_up,
            s_gate,
            s_logit,
            index_q,
            index_k,
            picked,
            read,
        ] = c.widths().map(|width| d.alloc(most * width));
        let table = rope_table(max_len, c.rot_dim, c.rope_theta);
        let mut rope = d.alloc(table.len());
        d.write(&mut rope, &table);
        let mut ones = d.alloc(c.experts);
        d.write(&mut ones, &vec![1.0; c.experts]);
        let half = c.rot_dim / 2;
        Self {
            most,
            widths: c.widths(),
            x,
            m: Mixing {
                normed,
                down,
                shares: shares_of,
                gates,
                mixed,
            },
            out,
            shared,
            q,
            gate,
            k,
            v,
            att,
            qkv,
            z,
            ab,
            router,
            ids,
            shares,
            e_gate,
            e_up,
            e_down,
            s_up,
            s_gate,
            s_logit,
            index_q,
            index_k,
            picked,
            read,
            last: d.alloc(c.width()),
            logits: d.alloc(c.vocab),
            rope,
            ones,
            freqs: (0..half)
                .map(|i| 1.0 / c.rope_theta.powf((2 * i) as f32 / c.rot_dim as f32))
                .collect(),
            mark: Mark {
                conv: (0..slots).map(|_| d.alloc(c.conv_width())).collect(),
                ssm: (0..slots).map(|_| d.alloc(c.ssm_width())).collect(),
                ngrams: c.ngrams.as_ref().map(|n| d.alloc(n.reach() * c.width())),
                tails: Vec::new(),
                recent: Vec::new(),
                len: 0,
            },
            marked: None,
            seq: Sequence::new(c, d, 0, max_len, caches, slots),
        }
    }

    /// The per-token buffers, in the order [`Config::widths`] has their
    /// widths.
    fn per_token(&mut self) -> [&mut D::Buffer; PER_TOKEN] {
        [
            &mut self.x,
            &mut self.m.normed,
            &mut self.m.down,
            &mut self.m.shares,
            &mut self.m.gates,
            &mut self.m.mixed,
            &mut self.out,
            &mut self.shared,
            &mut self.q,
            &mut self.gate,
            &mut self.k,
            &mut self.v,
            &mut self.att,
            &mut self.qkv,
            &mut self.z,
            &mut self.ab,
            &mut self.router,
            &mut self.ids,
            &mut self.shares,
            &mut self.e_gate,
            &mut self.e_up,
            &mut self.e_down,
            &mut self.s_up,
            &mut self.s_gate,
            &mut self.s_logit,
            &mut self.index_q,
            &mut self.index_k,
            &mut self.picked,
            &mut self.read,
        ]
    }

    /// Sizes the buffers for a batch of `n` tokens.
    fn batch(&mut self, device: &D, n: usize) {
        assert!(
            n <= self.most,
            "a batch of {n} tokens is more than {}",
            self.most
        );
        let widths = self.widths;
        for (buffer, width) in self.per_token().into_iter().zip(widths) {
            device.resize(buffer, n * width);
        }
    }
}

impl<D: Device> Sequence<D> {
    /// Allocates the state of sequence `id`, of up to `max_len` tokens,
    /// with `caches` key/value caches and `slots` linear layers' states,
    /// all as before any token.
    fn new(c: &Config, d: &D, id: usize, max_len: usize, caches: usize, slots: usize) -> Self {
        let kv_dim = c.kv_heads * c.head_dim;
        let zeroed = |len: usize| {
            let mut buf = d.alloc(len);
            d.write(&mut buf, &vec![0.0; len]);
            buf
        };
        Self {
            id,
            k_cache: (0..caches)
                .map(|_| d.alloc_cache(max_len * kv_dim))
                .collect(),
            v_cache: (0..caches)
                .map(|_| d.alloc_cache(max_len * kv_dim))
                .collect(),
            conv_state: (0..slots)
                .map(|_| [zeroed(c.conv_width()), zeroed(c.conv_width())])
                .collect(),
            parity: false,
            ssm_state: (0..slots).map(|_| zeroed(c.ssm_width())).collect(),
            ngram_state: c.ngrams.as_ref().map(|n| zeroed(n.reach() * c.width())),
            index: vec![Index::default(); caches],
            recent: Vec::new(),
            len: 0,
            max_len,
        }
    }
}

/// The cosines and sines of the angles rotary position embeddings rotate
/// by, laid out as [`Device::rope`] expects, for positions up to `max_len`
/// and `rot_dim` rotated elements per head. Each pair of elements rotates at
/// its own frequency.
fn rope_table(max_len: usize, rot_dim: usize, theta: f32) -> Vec<f32> {
    let half = rot_dim / 2;
    let mut table = Vec::with_capacity(max_len * rot_dim);
    for pos in 0..max_len {
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / rot_dim as f32);
            let (sin, cos) = (pos as f32 * freq).sin_cos();
            table.extend([cos, sin]);
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::gpu::{Cpu, Gpu, Packing, float::to_f16};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }

        fn floats(&mut self, n: usize, scale: f32, offset: f32) -> Vec<u8> {
            (0..n)
                .flat_map(|_| (self.next() * scale + offset).to_le_bytes())
                .collect()
        }

        /// A matrix of Q8_0 as the file lays it out.
        fn q8_0(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
            let mut data = Vec::new();
            for _ in 0..rows {
                let values: Vec<f32> = (0..cols).map(|_| self.next() * scale).collect();
                data.extend(quants::pack_q8_0(&values));
            }
            data
        }

        /// Blocks packed as `packing` has them: any bytes are a block, and
        /// the f16s that scale one are set small.
        fn packed(&mut self, weights: usize, packing: Packing) -> Vec<u8> {
            let bytes = packing.block_bytes();
            let mut data = Vec::new();
            for _ in 0..weights / quant::K_BLOCK {
                let at = data.len();
                data.extend((0..bytes).map(|_| ((self.next() + 1.0) * 128.0) as u8));
                let scales: &[(usize, f32)] = match packing {
                    Packing::Q4K | Packing::Q5K => &[(0, 2e-4), (2, 1.5e-3)],
                    Packing::Q6K => &[(208, 2e-5)],
                };
                for &(offset, size) in scales {
                    data[at + offset..][..2].copy_from_slice(&to_f16(size).to_le_bytes());
                }
            }
            data
        }
    }

    /// Writes a tiny random model in the file format as Qwen4's file is,
    /// in a directory of its own, and returns its path: four layers of
    /// which the last is full attention over the two blocks of four
    /// positions it picks, two streams, six experts of which a token goes
    /// through two, packed in Q4_K and Q6_K, a table of n-grams mixed in
    /// at the second layer, and a block after the layers that is left
    /// out.
    fn synthetic(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dwim-qwen4-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        let (hidden, streams, rank, layers, vocab) = (256, 2, 32, 4, 64);
        let (heads, kv_heads, head_dim, rot_dim) = (2, 1, 64, 32);
        let (k_heads, v_heads, state_dim) = (2, 4, 128);
        let (experts, used, expert_width, shared_width) = (6, 2, 256, 64);
        let (index_heads, index_dim, block, top) = (2, 32, 4, 8);
        let (row, kernel) = (32, 4);
        let sizes = [11u64, 13, 17, 19];
        let offsets = [0u64, 11, 24, 41];
        let (width, k_dim, v_dim) = (streams * hidden, k_heads * state_dim, v_heads * state_dim);
        let (q_dim, kv_dim) = (heads * head_dim, kv_heads * head_dim);
        let read = sizes.len() * row;
        let mut rng = Rng(42);
        let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
        // Weights are small so that the activations stay sane through the
        // layers.
        let mut q8 = |name: String, rows: usize, cols: usize| {
            let data = rng.q8_0(rows, cols, 1.0 / (cols as f32).sqrt());
            tensors.push((name, vec![cols, rows], gguf::Q8_0, data));
        };
        q8("output.weight".into(), vocab, hidden);
        q8("token_embd.weight".into(), vocab, hidden);
        q8(NGRAM_TABLE.into(), 60, row);
        q8("output_hc_down.weight".into(), rank, width);
        q8("output_hc_up.weight".into(), width, rank);
        for i in 0..layers {
            let p = format!("blk.{i}");
            for mix in ["hc_attn", "hc_ffn"] {
                q8(
                    format!("{p}.{mix}_down_inject.weight"),
                    rank + streams,
                    width,
                );
                q8(format!("{p}.{mix}_up.weight"), width, rank);
            }
            q8(format!("{p}.ffn_gate_shexp.weight"), shared_width, hidden);
            q8(format!("{p}.ffn_up_shexp.weight"), shared_width, hidden);
            q8(format!("{p}.ffn_down_shexp.weight"), hidden, shared_width);
            if i + 1 == layers {
                q8(format!("{p}.attn_q.weight"), 2 * q_dim, hidden);
                q8(format!("{p}.attn_k.weight"), kv_dim, hidden);
                q8(format!("{p}.attn_v.weight"), kv_dim, hidden);
                q8(format!("{p}.attn_output.weight"), hidden, q_dim);
            } else {
                q8(
                    format!("{p}.attn_qkv_gate.weight"),
                    2 * k_dim + 2 * v_dim,
                    hidden,
                );
                q8(format!("{p}.ssm_beta_alpha.weight"), 2 * v_heads, hidden);
                q8(format!("{p}.ssm_out.weight"), hidden, v_dim);
            }
        }
        let mut rng = Rng(7);
        let mut f32s = |name: String, dims: Vec<usize>, scale: f32, offset: f32| {
            let data = rng.floats(dims.iter().product(), scale, offset);
            tensors.push((name, dims, gguf::F32, data));
        };
        f32s("output_hc_norm.weight".into(), vec![width], 0.1, 1.0);
        for i in 0..layers {
            let p = format!("blk.{i}");
            f32s(format!("{p}.hc_attn_norm.weight"), vec![width], 0.1, 1.0);
            f32s(format!("{p}.hc_ffn_norm.weight"), vec![width], 0.1, 1.0);
            f32s(
                format!("{p}.ffn_gate_inp.weight"),
                vec![hidden, experts],
                0.2,
                0.0,
            );
            f32s(
                format!("{p}.ffn_gate_inp_shexp.weight"),
                vec![hidden],
                0.2,
                0.0,
            );
            if i + 1 == layers {
                f32s(format!("{p}.attn_q_norm.weight"), vec![head_dim], 0.1, 1.0);
                f32s(format!("{p}.attn_k_norm.weight"), vec![head_dim], 0.1, 1.0);
                let q = index_heads * index_dim;
                f32s(
                    format!("{p}.indexer.q_proj.weight"),
                    vec![hidden, q],
                    0.1,
                    0.0,
                );
                f32s(
                    format!("{p}.indexer.k_proj.weight"),
                    vec![hidden, index_dim],
                    0.1,
                    0.0,
                );
                f32s(
                    format!("{p}.indexer.q_norm.weight"),
                    vec![index_dim],
                    0.1,
                    1.0,
                );
                f32s(
                    format!("{p}.indexer.k_norm.weight"),
                    vec![index_dim],
                    0.1,
                    1.0,
                );
            } else {
                let channels = 2 * k_dim + v_dim;
                f32s(
                    format!("{p}.ssm_conv1d.weight"),
                    vec![CONV_KERNEL, channels],
                    0.5,
                    0.0,
                );
                f32s(format!("{p}.ssm_a"), vec![v_heads], 0.5, -0.6);
                f32s(format!("{p}.ssm_dt.bias"), vec![v_heads], 2.0, 0.0);
                f32s(format!("{p}.ssm_norm.weight"), vec![state_dim], 0.1, 1.0);
            }
            if i == 1 {
                f32s(format!("{p}.ple_key.weight"), vec![read, width], 0.1, 0.0);
                f32s(
                    format!("{p}.ple_value.weight"),
                    vec![read, hidden],
                    0.1,
                    0.0,
                );
                for norm in ["key", "query", "conv"] {
                    f32s(format!("{p}.ple_norm_{norm}.weight"), vec![width], 0.1, 1.0);
                }
            }
        }
        // The n-grams' convolution taps are in half precision, and the
        // experts are packed.
        let taps: Vec<u8> = (0..kernel * width)
            .flat_map(|_| to_f16(rng.next() * 0.5).to_le_bytes())
            .collect();
        tensors.push((
            "blk.1.ple_conv1d.weight".into(),
            vec![kernel, width],
            gguf::F16,
            taps,
        ));
        for i in 0..layers {
            let p = format!("blk.{i}");
            let weights = experts * expert_width * hidden;
            for (name, dims, dtype, packing) in [
                ("gate", [hidden, expert_width], gguf::Q4_K, Packing::Q4K),
                ("up", [hidden, expert_width], gguf::Q5_K, Packing::Q5K),
                ("down", [expert_width, hidden], gguf::Q6_K, Packing::Q6K),
            ] {
                tensors.push((
                    format!("{p}.ffn_{name}_exps.weight"),
                    vec![dims[0], dims[1], experts],
                    dtype,
                    rng.packed(weights, packing),
                ));
            }
        }
        let n = |v: usize| Value::U32(v as u32);
        let numbers = |v: &[u64]| Value::Array(v.iter().map(|&v| Value::U64(v)).collect());
        let blocks = layers + 1;
        let meta = vec![
            ("general.architecture", Value::Str(ARCHITECTURE.into())),
            ("qwen4exp.block_count", n(blocks)),
            ("qwen4exp.nextn_predict_layers", n(1)),
            ("qwen4exp.context_length", n(256)),
            ("qwen4exp.embedding_length", n(hidden)),
            ("qwen4exp.hyper_connection.count", n(streams)),
            ("qwen4exp.hyper_connection.low_rank", n(rank)),
            ("qwen4exp.attention.head_count", n(heads)),
            ("qwen4exp.attention.head_count_kv", n(kv_heads)),
            ("qwen4exp.attention.key_length", n(head_dim)),
            ("qwen4exp.attention.value_length", n(head_dim)),
            ("qwen4exp.rope.dimension_count", n(rot_dim)),
            ("qwen4exp.rope.freq_base", Value::F32(10000.0)),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                Value::F32(1e-6),
            ),
            ("qwen4exp.ssm.conv_kernel", n(CONV_KERNEL)),
            ("qwen4exp.ssm.state_size", n(state_dim)),
            ("qwen4exp.ssm.group_count", n(k_heads)),
            ("qwen4exp.ssm.time_step_rank", n(v_heads)),
            ("qwen4exp.ssm.inner_size", n(v_dim)),
            ("qwen4exp.expert_count", n(experts)),
            ("qwen4exp.expert_used_count", n(used)),
            ("qwen4exp.expert_feed_forward_length", n(expert_width)),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                n(shared_width),
            ),
            ("qwen4exp.attention.indexer.head_count", n(index_heads)),
            ("qwen4exp.attention.indexer.key_length", n(index_dim)),
            ("qwen4exp.attention.indexer.top_k", n(top)),
            (
                "qwen4exp.attention.compress_ratios",
                Value::Array(
                    (0..blocks)
                        .map(|i| n(if i + 1 >= layers { block } else { 0 }))
                        .collect(),
                ),
            ),
            (
                "qwen4exp.attention.recurrent_layers",
                Value::Array((0..blocks).map(|i| Value::Bool(i + 1 < layers)).collect()),
            ),
            ("qwen4exp.ple.layers", Value::Array(vec![n(1)])),
            ("qwen4exp.ple.ngram_size", n(3)),
            ("qwen4exp.ple.heads_per_ngram", n(2)),
            ("qwen4exp.ple.conv_kernel", n(kernel)),
            ("qwen4exp.ple.eos_token_id", n(9)),
            ("qwen4exp.embedding_length_per_layer_input", n(row)),
            ("qwen4exp.ple.layer_multipliers", numbers(&[3, 5, 7])),
            ("qwen4exp.ple.head_offsets", numbers(&offsets)),
            ("qwen4exp.ple.head_vocab_sizes", numbers(&sizes)),
        ];
        gguf::write(&path, &meta, &tensors).unwrap();
        path
    }

    fn load<D: Device>(path: &Path, device: D) -> Model<D> {
        Model::load(Arc::new(Gguf::open(path).unwrap()), device, 64, |_, _| {}).unwrap()
    }

    fn remove(path: &Path) {
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// Checks that every logit of `got` is within `tolerance` of `want`'s,
    /// relative to its size.
    fn close(got: &[f32], want: &[f32], tolerance: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (a, b) in got.iter().zip(want) {
            assert!(
                (a - b).abs() <= tolerance * (1.0 + b.abs()),
                "{what}: {a} vs {b}"
            );
        }
    }

    /// Tokens enough that the attention layer has more blocks before it
    /// than it attends over.
    fn tokens() -> Vec<u32> {
        (0..46).map(|i| (i * 5 % 43) as u32).collect()
    }

    #[test]
    fn hashes_ngrams_as_the_file_says() {
        let path = synthetic("hash");
        let config = Config::load(&Gguf::open(&path).unwrap()).unwrap();
        let ngrams = config.ngrams.unwrap();
        let hash = |before: &[u32], token: u32| {
            let mut rows = [0; 4];
            ngrams.hash(before, token, &mut rows);
            rows
        };
        // 4 after 1 and 2: the pair is 4 * 3 ^ 2 * 5 = 6, and the three
        // 6 ^ 1 * 7 = 1, each taken modulo its parts' sizes.
        assert_eq!(hash(&[1, 2], 4), [6, 11 + 6, 24 + 1, 41 + 1]);
        // Before the text began the tokens are the ending token, 9: the
        // pair is 12 ^ 45 = 33 and the three 33 ^ 63 = 30.
        assert_eq!(hash(&[], 4), [0, 11 + 7, 24 + 13, 41 + 11]);
        // An n-gram does not reach across the ending token, nor to the
        // tokens before it; but a token that is itself the ending token
        // still reaches back.
        assert_eq!(hash(&[1, 9], 4), hash(&[], 4));
        // The pair is 6 again, and the three 6 ^ 63 = 57, which is 6
        // modulo 17 and nothing modulo 19.
        assert_eq!(hash(&[9, 2], 4), [6, 11 + 6, 24 + 6, 41]);
        assert_ne!(hash(&[1, 2], 9), hash(&[], 9));
        remove(&path);
    }

    #[test]
    fn a_batch_gives_what_its_tokens_give_one_by_one() {
        let path = synthetic("batch");
        let tokens = tokens();
        let mut whole = load(&path, Cpu);
        let want = whole.forward(&tokens, 0);
        assert!(want.iter().all(|v| v.is_finite()));
        assert!(want.iter().any(|&v| v != 0.0));
        // One at a time, and in batches that end inside a block of
        // positions and inside the n-grams' reach.
        let mut single = load(&path, Cpu);
        let mut got = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
            got = single.forward(&[token], i);
        }
        close(&got, &want, 1e-4, "one by one");
        let mut parts = load(&path, Cpu);
        let mut at = 0;
        for len in [5, 1, 13, 2, 25] {
            got = parts.forward(&tokens[at..at + len], at);
            at += len;
        }
        close(&got, &want, 1e-4, "in parts");
        // The order of the tokens matters to it.
        let mut other = tokens.clone();
        other.swap(3, 30);
        assert_ne!(load(&path, Cpu).forward(&other, 0), want);
        remove(&path);
    }

    #[test]
    fn restores_a_saved_state() {
        let path = synthetic("state");
        let tokens = tokens();
        // A conversation of two batches, and one that takes up from the
        // first's saved state, which ends inside a block: the same
        // logits, since the state holds the caches exactly.
        let mut whole = load(&path, Cpu);
        whole.forward(&tokens[..22], 0);
        let state = whole.save(22).unwrap();
        let want = whole.forward(&tokens[22..], 22);
        let mut resumed = load(&path, Cpu);
        assert_eq!(resumed.restore(&state).unwrap(), 22);
        assert_eq!(resumed.forward(&tokens[22..], 22), want);
        assert!(resumed.restore(&state[..100]).is_err());

        // Reset, the model is as it was when loaded: the same logits for
        // the same tokens from the start.
        let fresh = load(&path, Cpu).forward(&tokens[..22], 0);
        whole.reset();
        assert_eq!(whole.forward(&tokens[..22], 0), fresh);
        remove(&path);
    }

    /// Runs a sequence through the model on `device` three ways, and
    /// returns the logits after it each time: straight through; with a
    /// detour of other tokens after the first of it, which stay as if
    /// they were the sequence's; and with the detour taken from a mark
    /// that is rewound to before the sequence goes on.
    fn rewinding<D: Device>(path: &Path, device: D) -> [Vec<f32>; 3] {
        let tokens = tokens();
        let (first, rest) = tokens.split_at(14);
        let mut model = load(path, device);
        model.forward(first, 0);
        let straight = model.forward(rest, 14);
        model.reset();
        model.forward(first, 0);
        model.forward(&[11, 2, 30, 8, 1, 6], 14);
        let detoured = model.forward(rest, 20);
        model.reset();
        model.forward(first, 0);
        assert!(model.mark());
        model.forward(&[11, 2, 30, 8, 1, 6], 14);
        model.rewind_to_mark().unwrap();
        let rewound = model.forward(rest, 14);
        [straight, detoured, rewound]
    }

    #[test]
    fn rewinds_to_a_mark() {
        let path = synthetic("mark");
        // The detour leaves the layers' states behind, and the rewind
        // takes them back: the same logits as without the detour.
        let [straight, detoured, rewound] = rewinding(&path, Cpu);
        assert_ne!(straight, detoured);
        assert_eq!(straight, rewound);
        match Gpu::new() {
            Ok(gpu) if gpu.takes_packed() => {
                let [straight, _, rewound] = rewinding(&path, gpu);
                close(&rewound, &straight, 2e-3, "rewound on the GPU");
            }
            Ok(gpu) => eprintln!(
                "skipping the GPU rewind: {} takes no packed weights",
                gpu.name()
            ),
            Err(e) => eprintln!("skipping the GPU rewind: {e}"),
        }
        // There is no mark to rewind to before one is made, nor after a
        // reset.
        let mut model = load(&path, Cpu);
        assert!(model.rewind_to_mark().is_err());
        model.forward(&[3, 17], 0);
        assert!(model.mark());
        model.reset();
        assert!(model.rewind_to_mark().is_err());
        remove(&path);
    }

    #[test]
    fn gpu_agrees_with_cpu() {
        let path = synthetic("gpu");
        let tokens = tokens();
        let run = |model: &mut dyn LanguageModel| {
            [
                model.forward(&tokens[..5], 0),
                model.forward(&tokens[5..6], 5),
                model.forward(&tokens[6..], 6),
            ]
        };
        let cpu = run(&mut load(&path, Cpu));
        assert_ne!(cpu[0], cpu[1]);
        match Gpu::new() {
            Ok(gpu) if gpu.takes_packed() => {
                let gpu = run(&mut load(&path, gpu));
                for ((cpu, gpu), what) in cpu.iter().zip(&gpu).zip(["first", "second", "third"]) {
                    close(gpu, cpu, 1e-2, what);
                }
            }
            Ok(gpu) => eprintln!(
                "skipping the GPU comparison: {} takes no packed weights",
                gpu.name()
            ),
            Err(e) => eprintln!("skipping the GPU comparison: {e}"),
        }
        remove(&path);
    }

    /// Greedy completion of a prompt by the real model, if its files are
    /// in the cache: run with `--ignored --nocapture` and compare with
    /// what llama.cpp says.
    #[test]
    #[ignore]
    fn real_model_completes_a_prompt() {
        let named = crate::model::Model::Qwen35b;
        let weights = named.weights().unwrap();
        let path = weights.path(&weights.dir().unwrap());
        if !path.exists() {
            eprintln!("skipping: no model at {}", path.display());
            return;
        }
        let gguf = Arc::new(Gguf::open(&path).unwrap());
        let format = named.format(&gguf).unwrap();
        let tokenizer = format.tokenizer();
        let start = std::time::Instant::now();
        let mut model = Model::load(gguf, Gpu::new().unwrap(), 256, |_, _| {}).unwrap();
        eprintln!("loaded in {:.1}s", start.elapsed().as_secs_f32());
        let mut tokens = tokenizer.encode("The capital of France is").unwrap();
        // The prompt first, then the tokens one at a time.
        let decode = 16;
        let mut text = Vec::new();
        let start = std::time::Instant::now();
        let mut logits = model.forward(&tokens, 0);
        eprintln!(
            "prompt: {:.1} tok/s",
            tokens.len() as f32 / start.elapsed().as_secs_f32()
        );
        let start = std::time::Instant::now();
        for _ in 0..decode {
            let next = (0..logits.len())
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap() as u32;
            text.extend_from_slice(tokenizer.decode(next));
            tokens.push(next);
            logits = model.forward(&tokens[tokens.len() - 1..], tokens.len() - 1);
        }
        eprintln!(
            "decode: {:.1} tok/s over {decode} tokens",
            decode as f32 / start.elapsed().as_secs_f32()
        );
        let text = String::from_utf8_lossy(&text);
        eprintln!("completion: {text:?}");
        assert!(text.starts_with(" Paris"), "{text:?}");
    }

    #[test]
    fn untiling_puts_value_heads_back_by_key_head() {
        // Tiled: head j shares key head j % 2; grouped: head h shares h / 3.
        let tiled: Vec<u32> = vec![0, 1, 0, 1, 0, 1];
        let grouped = untile(&tiled, 2, 6, 1);
        assert_eq!(grouped, [0, 0, 0, 1, 1, 1]);
        let tiled: Vec<u32> = (0..6).collect();
        assert_eq!(untile(&tiled, 2, 6, 1), [0, 2, 4, 1, 3, 5]);
    }
}
