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
    use proptest::{
        collection::vec, prelude::*, sample::Index, test_runner::FileFailurePersistence,
    };

    use super::*;

    proptest! {
        #![proptest_config(config(256))]

        /// The tokens a sampler picks among are the ones its settings
        /// allow, as a slower sampler works them out: the first of all the
        /// tokens ranked by logit, as many as the cuts keep, each with its
        /// probability.
        #[test]
        fn picks_among_the_tokens_its_settings_allow(
            logits in logits(30.0, 120),
            sampling in sampling(),
        ) {
            let (candidates, total) = sampler(&sampling).candidates(&logits);
            let ranking = ranking(&logits);
            let probs = probabilities(&logits, &ranking, &sampling, SLACK);

            let tokens: Vec<u32> = candidates.iter().map(|&(token, _)| token).collect();
            prop_assert!(
                ranking.starts_with(&tokens),
                "picks among {tokens:?}, not the first of {ranking:?}"
            );

            // No more of them than cuts a little looser keep, and no fewer
            // than cuts a little tighter do.
            let most = allowed(&probs, &sampling, SLACK);
            let tighter = probabilities(&logits, &ranking, &sampling, -SLACK);
            let least = allowed(&tighter, &sampling, -SLACK);
            prop_assert!(
                (least..=most).contains(&tokens.len()),
                "picks among {} tokens, not {least} to {most}",
                tokens.len()
            );

            for (&(token, p), &expected) in candidates.iter().zip(&probs) {
                prop_assert!(
                    (p as f64 - expected).abs() <= 1e-5 + 1e-4 * expected,
                    "token {token} has a probability of {p}, not {expected}"
                );
            }
            let sum: f32 = candidates.iter().map(|&(_, p)| p).sum();
            prop_assert!(
                (total - sum).abs() <= 1e-6,
                "the total is {total}, and the probabilities add up to {sum}"
            );
        }

        /// What `sample` and `verify` return is one of the tokens the
        /// sampler picks among, and `verify` says it is the draft when it
        /// is.
        #[test]
        fn returns_a_token_it_picks_among(
            logits in logits(30.0, 120),
            sampling in sampling(),
            draft in any::<Index>(),
        ) {
            let mut sampler = sampler(&sampling);
            let (candidates, _) = sampler.candidates(&logits);
            let picks_among = |token| candidates.iter().any(|&(candidate, _)| candidate == token);
            let draft = draft.index(logits.len()) as u32;
            for _ in 0..16 {
                let token = sampler.sample(&logits);
                prop_assert!(picks_among(token), "sample returned {token}");
                let (token, accepted) = sampler.verify(&logits, draft);
                prop_assert!(picks_among(token), "verify returned {token} for {draft}");
                prop_assert_eq!(accepted, token == draft);
            }
        }

        /// At a temperature of zero the most likely token is the only one
        /// that comes out, the one with the lower id of two as likely.
        #[test]
        fn picks_the_most_likely_at_a_temperature_of_zero(
            logits in logits(30.0, 120),
            sampling in sampling(),
            draft in any::<Index>(),
        ) {
            let mut sampler = sampler(&Sampling { temperature: 0.0, ..sampling });
            let most_likely = ranking(&logits)[0];
            let draft = draft.index(logits.len()) as u32;
            prop_assert_eq!(sampler.sample(&logits), most_likely);
            prop_assert_eq!(sampler.verify(&logits, draft), (most_likely, draft == most_likely));
        }

        /// Two samplers with the same settings and seed return the same
        /// tokens.
        #[test]
        fn picks_the_same_tokens_from_the_same_seed(
            logits in logits(30.0, 120),
            sampling in sampling(),
            draft in any::<Index>(),
        ) {
            let (mut one, mut other) = (sampler(&sampling), sampler(&sampling));
            let draft = draft.index(logits.len()) as u32;
            for _ in 0..16 {
                prop_assert_eq!(one.sample(&logits), other.sample(&logits));
                prop_assert_eq!(one.verify(&logits, draft), other.verify(&logits, draft));
            }
        }
    }

    proptest! {
        #![proptest_config(config(32))]

        /// Over many picks, `sample` returns each token as often as its
        /// probability says.
        #[test]
        fn sample_returns_each_token_as_often_as_its_probability(
            logits in logits(3.0, 12),
            sampling in sampling(),
        ) {
            let mut sampler = sampler(&sampling);
            let mut counts = vec![0; logits.len()];
            for _ in 0..DRAWS {
                counts[sampler.sample(&logits) as usize] += 1;
            }
            as_often_as_probable(&counts, &sampler.candidates(&logits))?;
        }

        /// Over many picks, `verify` returns each token as often as
        /// `sample` does, whatever token is the draft: one the sampler
        /// picks among or not.
        #[test]
        fn verify_returns_each_token_as_often_as_sample(
            logits in logits(3.0, 12),
            sampling in sampling(),
            draft in any::<Index>(),
        ) {
            let mut sampler = sampler(&sampling);
            let draft = draft.index(logits.len()) as u32;
            let mut counts = vec![0; logits.len()];
            for _ in 0..DRAWS {
                counts[sampler.verify(&logits, draft).0 as usize] += 1;
            }
            as_often_as_probable(&counts, &sampler.candidates(&logits))?;
        }
    }

    /// What proptest runs a test with: `cases` cases, and the seeds of the
    /// ones that fail kept in a file in this repository, to run first the
    /// next time. Where proptest would keep them itself is beside the
    /// repository, since `lib.rs` is at its top.
    fn config(cases: u32) -> ProptestConfig {
        ProptestConfig {
            cases,
            failure_persistence: Some(Box::new(FileFailurePersistence::Direct(
                "proptest-regressions/inference/sampler.txt",
            ))),
            ..ProptestConfig::default()
        }
    }

    /// Logits for a vocabulary of up to `most` tokens, within `spread` of
    /// zero, some of them whole numbers so that tokens tie. All are finite:
    /// what a sampler does with a logit that is not a number is not
    /// settled.
    fn logits(spread: f32, most: usize) -> impl Strategy<Value = Vec<f32>> {
        let whole = (-spread as i32..=spread as i32).prop_map(|logit| logit as f32);
        vec(prop_oneof![-spread..spread, whole], 1..=most)
    }

    /// Settings a sampler may be given, in range and out of it: a `top_p`
    /// below zero or above one, a `min_p` above one, a `top_k` of more
    /// tokens than there are.
    fn sampling() -> impl Strategy<Value = Sampling> {
        (
            prop_oneof![1 => Just(0.0f32), 5 => 0.01f32..10.0],
            prop_oneof![1 => Just(0usize), 2 => 1usize..40],
            prop_oneof![2 => Just(1.0f32), 1 => Just(0.0f32), 4 => -0.5f32..1.5],
            prop_oneof![2 => Just(0.0f32), 3 => 0.0f32..0.3, 1 => -0.5f32..1.5],
            any::<u64>(),
        )
            .prop_map(|(temperature, top_k, top_p, min_p, seed)| Sampling {
                temperature,
                top_k,
                top_p,
                min_p,
                seed,
            })
    }

    fn sampler(sampling: &Sampling) -> Sampler {
        Sampler::new(
            sampling.temperature,
            sampling.top_k,
            sampling.top_p,
            sampling.min_p,
            sampling.seed,
        )
    }

    /// Every token of `logits` from the most likely, the lower id first of
    /// two as likely.
    fn ranking(logits: &[f32]) -> Vec<u32> {
        let mut tokens: Vec<u32> = (0..logits.len() as u32).collect();
        tokens.sort_by(|&a, &b| {
            let (a_logit, b_logit) = (logits[a as usize], logits[b as usize]);
            b_logit.partial_cmp(&a_logit).unwrap().then(a.cmp(&b))
        });
        tokens
    }

    /// The probability of each token the cut by rank keeps, from the most
    /// likely, in double precision: the cut keeps the `top_k` first of
    /// `ranking`, or with a `top_k` of zero the ones within
    /// [`LOGIT_CUTOFF`] of the first, give or take `slack` of it. At a
    /// temperature of zero the first is certain.
    fn probabilities(logits: &[f32], ranking: &[u32], sampling: &Sampling, slack: f64) -> Vec<f64> {
        if sampling.temperature == 0.0 {
            return vec![1.0];
        }
        let (top_k, cutoff) = match sampling.top_k {
            0 => (usize::MAX, LOGIT_CUTOFF as f64 * (1.0 + slack)),
            top_k => (top_k, f64::INFINITY),
        };
        let top = logits[ranking[0] as usize] as f64;
        let weights: Vec<f64> = ranking
            .iter()
            .take(top_k)
            .map(|&token| (top - logits[token as usize] as f64) / sampling.temperature as f64)
            .take_while(|&behind| behind <= cutoff)
            .map(|behind| (-behind).exp())
            .collect();
        let sum: f64 = weights.iter().sum();
        weights.iter().map(|weight| weight / sum).collect()
    }

    /// How many of `probs`, from the most likely, `top_p` and `min_p` keep,
    /// with each cut looser by `slack`, or tighter by it if it is negative:
    /// never fewer than one.
    fn allowed(probs: &[f64], sampling: &Sampling, slack: f64) -> usize {
        let mut before = 0.0;
        let mut n = 0;
        while n < probs.len()
            && before < sampling.top_p as f64 + slack
            && probs[n] * (1.0 + slack) >= sampling.min_p as f64 * probs[0]
        {
            before += probs[n];
            n += 1;
        }
        n.max(1)
    }

    /// Fails unless `counts`, how often each token came out of [`DRAWS`]
    /// picks, are what the probabilities of `candidates` say, give or take
    /// what chance moves them by: six standard deviations, which a sound
    /// sampler is outside of once in a billion times.
    fn as_often_as_probable(
        counts: &[usize],
        (candidates, total): &(Vec<(u32, f32)>, f32),
    ) -> Result<(), TestCaseError> {
        let mut among = 0;
        for &(token, p) in candidates {
            let expected = (p / total) as f64;
            let seen = counts[token as usize] as f64 / DRAWS as f64;
            let chance = 6.0 * (expected * (1.0 - expected) / DRAWS as f64).sqrt() + 1e-3;
            prop_assert!(
                (seen - expected).abs() <= chance,
                "token {token} came out {seen} of the time, not {expected}"
            );
            among += counts[token as usize];
        }
        prop_assert_eq!(among, DRAWS, "a token came out that is not picked among");
        Ok(())
    }

    /// How far the cuts of the slower sampler are moved to allow for the
    /// rounding of single precision: a token this close to a cut may be
    /// kept or not.
    const SLACK: f64 = 1e-3;

    /// How many picks a test of how often tokens come out makes.
    const DRAWS: usize = 20_000;
}
