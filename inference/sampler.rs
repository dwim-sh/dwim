use crate::model::Sampling;

/// Picks the next token from a model's logits: from the `top_k` most likely
/// tokens, or from all of them if `top_k` is zero, then the smallest set of
/// those whose probability reaches `top_p`,
/// leaving out any less than `min_p` times as likely as the most likely, at
/// `temperature`. A temperature of zero always picks the most likely token.
pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    /// What the random numbers it samples with started from.
    pub seed: u64,
    rng: Rng,
}

impl Sampler {
    /// The sampler's settings.
    pub fn sampling(&self) -> Sampling {
        Sampling {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            seed: self.seed,
        }
    }

    pub fn new(temperature: f32, top_k: usize, top_p: f32, min_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
            rng: Rng(seed.max(1)),
        }
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let (kept, total) = self.candidates(logits);
        let r = self.rng.next() * total;
        let mut acc = 0.0;
        for &(token, p) in &kept {
            acc += p;
            if r < acc {
                return token;
            }
        }
        kept[kept.len() - 1].0
    }

    /// Checks `draft`, a token proposed for `logits`, as speculative
    /// sampling does: it is accepted with the probability `sample` would
    /// pick it, and otherwise another token is picked from the rest in
    /// proportion to their probabilities, so that the tokens come out
    /// distributed as `sample`'s picks are. Returns the token, and whether
    /// it is the draft.
    pub fn verify(&mut self, logits: &[f32], draft: u32) -> (u32, bool) {
        let (kept, total) = self.candidates(logits);
        let p = kept
            .iter()
            .find(|&&(token, _)| token == draft)
            .map_or(0.0, |&(_, p)| p);
        if p >= total || self.rng.next() * total < p {
            return (draft, true);
        }
        let r = self.rng.next() * (total - p);
        let mut acc = 0.0;
        let mut last = draft;
        for &(token, p) in kept.iter().filter(|&&(token, _)| token != draft) {
            acc += p;
            if r < acc {
                return (token, false);
            }
            last = token;
        }
        (last, false)
    }

    /// The tokens the sampler picks among for `logits`, most likely first,
    /// each with its probability, and the total of those: the top k at the
    /// temperature, cut to top_p and min_p. At a temperature of zero, the
    /// most likely alone, certain.
    fn candidates(&self, logits: &[f32]) -> (Vec<(u32, f32)>, f32) {
        let ranked = self.rank(logits);
        if self.temperature == 0.0 {
            return (vec![(ranked[0].0, 1.0)], 1.0);
        }
        let probs = self.softmax(&ranked);
        self.truncate(&ranked, &probs)
    }

    /// The tokens for `logits` that are not cut by rank, most likely
    /// first, each with its logit: the `top_k` most likely, or every one
    /// that could be picked if `top_k` is zero.
    fn rank(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        if self.top_k == 0 {
            self.rank_logit_cutoff(logits)
        } else {
            self.rank_top_k(logits)
        }
    }

    /// Every token that could be picked with none cut by rank, most
    /// likely first, each with its logit: the ones within [`LOGIT_CUTOFF`]
    /// of the most likely at the temperature.
    fn rank_logit_cutoff(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let floor = max - LOGIT_CUTOFF * self.temperature;
        let mut candidates: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &logit)| logit >= floor)
            .map(|(token, &logit)| (token as u32, logit))
            .collect();
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        candidates
    }

    /// The `top_k` most likely tokens, most likely first, each with its
    /// logit.
    fn rank_top_k(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        // The top k in one pass over the logits, kept in order: a
        // vocabulary is a quarter of a million entries, and k is
        // twenty.
        let k = self.top_k.min(logits.len());
        let mut candidates: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        for (token, &logit) in logits.iter().enumerate() {
            if candidates.len() == k && logit <= candidates[k - 1].1 {
                continue;
            }
            let at = candidates.partition_point(|&(_, l)| l >= logit);
            candidates.insert(at, (token as u32, logit));
            candidates.truncate(k);
        }
        candidates
    }

    /// The probability of each of `ranked`, tokens with their logits, most
    /// likely first, at the temperature, which is not zero. They sum to
    /// one.
    fn softmax(&self, ranked: &[(u32, f32)]) -> Vec<f32> {
        let max = ranked[0].1;
        let mut probs: Vec<f32> = ranked
            .iter()
            .map(|&(_, logit)| ((logit - max) / self.temperature).exp())
            .collect();
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
        probs
    }

    /// `ranked` cut to `top_p` and `min_p`: the tokens that are left, most
    /// likely first, each with its probability, which `probs` has for each
    /// of `ranked`, and the total of those.
    fn truncate(&self, ranked: &[(u32, f32)], probs: &[f32]) -> (Vec<(u32, f32)>, f32) {
        // The stricter of the two cuts, and the most likely token whatever
        // they say: there is always one to pick.
        let n = self.count_top_p(probs).min(self.count_min_p(probs)).max(1);
        let kept = ranked[..n]
            .iter()
            .zip(probs)
            .map(|(&(token, _), &p)| (token, p))
            .collect();
        (kept, probs[..n].iter().sum())
    }

    /// How many of the most likely tokens it takes for their
    /// probabilities, `probs`, to reach a total of `top_p`: all of them if
    /// they do not reach it.
    fn count_top_p(&self, probs: &[f32]) -> usize {
        let mut total = 0.0;
        let mut n = 0;
        while n < probs.len() && total < self.top_p {
            total += probs[n];
            n += 1;
        }
        n
    }

    /// How many of the most likely tokens are at least `min_p` times as
    /// likely as the most likely, the first of `probs`. This cut scales
    /// with how sure the model is, where `top_p` at a flat distribution
    /// keeps a long tail of unlikely tokens.
    fn count_min_p(&self, probs: &[f32]) -> usize {
        let floor = self.min_p * probs[0];
        probs.iter().take_while(|&&p| p >= floor).count()
    }
}

/// How far below the most likely token's logit, at a temperature of one,
/// a token is still a candidate when none is cut by rank: one further
/// down is less than two billionths as likely, and a vocabulary of them
/// together less than a thousandth.
const LOGIT_CUTOFF: f32 = 20.0;

/// xorshift64*, uniform in [0, 1).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545F4914F6CDD1D);
        (bits >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_from_the_top_k_in_order() {
        let mut logits = vec![0.0; 1000];
        logits[7] = 5.0;
        logits[300] = 4.0;
        logits[999] = 3.0;
        let mut greedy = Sampler::new(0.0, 20, 0.95, 0.0, 1);
        assert_eq!(greedy.sample(&logits), 7);
        // At a low temperature the top token is all but certain, and with
        // top_p of nearly nothing it is the only one kept.
        let mut sampler = Sampler::new(1.0, 3, 0.01, 0.0, 1);
        for _ in 0..20 {
            assert_eq!(sampler.sample(&logits), 7);
        }
        // With k of two, the third never comes up.
        let mut sampler = Sampler::new(100.0, 2, 1.0, 0.0, 1);
        let picks: std::collections::HashSet<u32> =
            (0..200).map(|_| sampler.sample(&logits)).collect();
        assert!(picks.contains(&7) && picks.contains(&300) && !picks.contains(&999));
    }

    #[test]
    fn drops_tokens_far_less_likely_than_the_top() {
        let mut logits = vec![0.0; 1000];
        logits[7] = 5.0;
        logits[300] = 4.0;
        logits[999] = 0.0;
        // The second is e^-1 as likely as the first, the rest e^-5: a min_p
        // between keeps the first two and drops the rest, with top_p and
        // top_k wide open.
        let mut sampler = Sampler::new(1.0, 1000, 1.0, 0.1, 1);
        let picks: std::collections::HashSet<u32> =
            (0..200).map(|_| sampler.sample(&logits)).collect();
        assert!(picks.contains(&7) && picks.contains(&300) && picks.len() == 2);
        // A min_p of one keeps the most likely alone.
        let mut sampler = Sampler::new(1.0, 1000, 1.0, 1.0, 1);
        for _ in 0..20 {
            assert_eq!(sampler.sample(&logits), 7);
        }
    }

    #[test]
    fn keeps_the_most_likely_whatever_the_cut() {
        let mut logits = vec![0.0; 1000];
        logits[7] = 5.0;
        logits[300] = 4.0;
        let samplers = [
            Sampler::new(1.0, 20, 0.0, 0.0, 1),
            Sampler::new(1.0, 20, -1.0, 0.0, 1),
            Sampler::new(1.0, 20, 1.0, 2.0, 1),
            Sampler::new(1.0, 0, 0.0, 0.0, 1),
        ];
        for mut sampler in samplers {
            for _ in 0..20 {
                assert_eq!(sampler.sample(&logits), 7);
            }
            assert_eq!(sampler.verify(&logits, 7), (7, true));
        }
    }
}
