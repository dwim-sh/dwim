//! The `read` tool against its Lean spec, `specs/Dwim/Tools/Read.lean`.
//!
//! The spec says what a read gives of a file: the lines the page holds,
//! each under its number and as it is shown, how many lines the file has,
//! how many of the lines shown were cut, and where the note says the next
//! page starts; and what a request that leaves the start or the number of
//! lines out asks for. `lake exe read-oracle` answers for the spec, and
//! `page` and `range` must answer the same. The code's answer is read from
//! the page as the model gets it, its note included, so what is compared
//! is what the model is told.
//!
//! The cases are files from more than one generator, since the limits of a
//! page are far apart: small files of every shape, with lines of characters
//! of one to four bytes, empty lines, and each line ending; files of lines
//! a byte either side of the most a page shows of one; files of more lines
//! than a page holds; and files whose lines fill a page's bytes, with a
//! line sized so that the page ends at its limit and a byte either side.
//! As with compaction, it says how often the cases reach each way a page
//! ends, cases are the same on every run unless `--random` is given, and a
//! disagreement is shrunk and reported with the command that runs it again.

use std::time::{SystemTime, UNIX_EPOCH};

use dwim::tools::read::{LINE, PAGE, page, range};
use serde_json::{Map, Value};

use crate::{
    Result,
    spec::{Rng, ask},
};

/// Files the code is compared with the spec on, unless asked for another
/// number.
const CASES: u64 = 10_000;

/// Cases the oracle is asked at a time, so that memory stays the same
/// however many are asked for.
const BATCH: u64 = 10_000;

/// Most bytes in a page, which the generators aim at.
const BYTES: usize = 48 << 10;

/// The file's path, in every case.
const PATH: &str = "f";

/// The starts and the numbers of lines the requests are made of: one left
/// out, and numbers at and either side of where a request changes.
const ASKED: [Option<u64>; 8] = [
    None,
    Some(0),
    Some(1),
    Some(2),
    Some(999),
    Some(1000),
    Some(1001),
    Some(50_000),
];

/// What the command line asks for: the seed of the first case, and how
/// many cases.
struct Args {
    seed: u64,
    cases: u64,
}

impl Args {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut parsed = Args {
            seed: 0,
            cases: CASES,
        };
        while let Some(arg) = args.next() {
            let mut number = |name: &str| -> Result<u64> {
                args.next()
                    .and_then(|n| n.parse().ok())
                    .ok_or_else(|| format!("{name} takes a number").into())
            };
            match arg.as_str() {
                "--seed" => parsed.seed = number("--seed")?,
                "--cases" => parsed.cases = number("--cases")?,
                "--random" => {
                    parsed.seed = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64
                }
                _ => {
                    return Err(
                        format!("read takes --seed, --cases and --random, not '{arg}'").into(),
                    );
                }
            }
        }
        Ok(parsed)
    }
}

/// Compares the code with the spec on the cases asked for and on the
/// requests, and says whether they agreed on all.
pub fn run(args: impl Iterator<Item = String>) -> Result<bool> {
    let Args { seed, cases } = Args::parse(args)?;
    let mut reached = Reached::default();
    for first in (0..cases).step_by(BATCH as usize) {
        let batch: Vec<Case> = (first..cases.min(first + BATCH))
            .map(|i| Case::new(seed.wrapping_add(i)))
            .collect();
        let input: String = batch.iter().map(Case::written).collect();
        let spec = ask("read-oracle", &input)?;
        let mut answers = spec.lines();
        for (i, case) in batch.iter().enumerate() {
            let spec = answers.next().ok_or("the oracle left a read unanswered")?;
            let code = case.answer();
            if code != spec {
                let seed = seed.wrapping_add(first + i as u64);
                eprintln!("difftest: read: the case of seed {seed} disagrees");
                let small = shrink(case.clone())?;
                let spec = ask("read-oracle", &small.written())?;
                eprintln!(
                    "  shrunk to {} lines:\n  case: {}  code: {}\n  spec: {}",
                    small.lines.len(),
                    small.written(),
                    small.answer(),
                    spec.trim_end()
                );
                eprintln!("  again: cargo run --bin difftest read --seed {seed} --cases 1");
                return Ok(false);
            }
            reached.count(case, &code);
        }
    }
    let requests: Vec<(Option<u64>, Option<u64>)> = ASKED
        .iter()
        .flat_map(|&start| ASKED.iter().map(move |&lines| (start, lines)))
        .collect();
    let input: String = requests
        .iter()
        .map(|&(start, lines)| format!("request {} {}\n", asked(start), asked(lines)))
        .collect();
    let spec = ask("read-oracle", &input)?;
    let mut answers = spec.lines();
    for &(start, lines) in &requests {
        let spec = answers
            .next()
            .ok_or("the oracle left a request unanswered")?;
        let code = requested(start, lines);
        if code != spec {
            eprintln!(
                "difftest: read: the request of start {} and lines {} disagrees\n  code: {code}\n  spec: {spec}",
                asked(start),
                asked(lines)
            );
            return Ok(false);
        }
    }
    println!(
        "read: the code agrees with the spec on {cases} reads, seeds {seed} on, and {} requests",
        requests.len()
    );
    reached.print(cases);
    Ok(true)
}

/// The smallest case found, from `case`, that still disagrees with the
/// spec: with lines left out, a shorter line, an earlier start, or fewer
/// lines asked for at a time, for as long as a smaller one disagrees.
fn shrink(mut case: Case) -> Result<Case> {
    loop {
        let smaller = case.smaller();
        if smaller.is_empty() {
            return Ok(case);
        }
        let input: String = smaller.iter().map(Case::written).collect();
        let spec = ask("read-oracle", &input)?;
        let next = smaller
            .into_iter()
            .zip(spec.lines())
            .find(|(small, spec)| small.answer() != *spec);
        match next {
            Some((small, _)) => case = small,
            None => return Ok(case),
        }
    }
}

/// What a request for `start` and `lines` asks for, as the oracle writes
/// it: the line to start from and the most lines, or that it is refused.
fn requested(start: Option<u64>, lines: Option<u64>) -> String {
    let mut arguments = Map::new();
    arguments.insert("path".to_string(), PATH.into());
    if let Some(start) = start {
        arguments.insert("start".to_string(), start.into());
    }
    if let Some(lines) = lines {
        arguments.insert("lines".to_string(), lines.into());
    }
    match range(&Value::Object(arguments)) {
        Ok((start, lines)) => format!(
            "start={} most={}",
            start.unwrap_or(1),
            lines.unwrap_or(PAGE)
        ),
        Err(_) => "refused".to_string(),
    }
}

/// A number a request gives, as the oracle reads it, or `-` for one left
/// out.
fn asked(number: Option<u64>) -> String {
    number.map_or("-".to_string(), |n| n.to_string())
}

/// How many cases each generator made, and how many reached each way a
/// page ends: at the file's end, at the lines asked for, or at the page's
/// bytes; with nothing to show, past the end of a file or in an empty one;
/// and how many cut a line.
#[derive(Default)]
struct Reached {
    kinds: [u64; 4],
    end: u64,
    lines: u64,
    bytes: u64,
    nothing: u64,
    empty: u64,
    cut: u64,
}

impl Reached {
    fn count(&mut self, case: &Case, answer: &str) {
        self.kinds[case.kind as usize] += 1;
        let field = |name: &str| {
            answer
                .split(' ')
                .find_map(|field| field.strip_prefix(name))
                .unwrap_or("")
        };
        let shown = match field("lines=").split_once('-') {
            Some((first, last)) => {
                last.parse::<u64>().unwrap_or(0) + 1 - first.parse::<u64>().unwrap_or(0)
            }
            None => 0,
        };
        if shown == 0 && case.lines.is_empty() {
            self.empty += 1;
        } else if shown == 0 {
            self.nothing += 1;
        } else if field("next=") == "end" {
            self.end += 1;
        } else if shown == case.most as u64 {
            self.lines += 1;
        } else {
            self.bytes += 1;
        }
        self.cut += u64::from(field("cut=") != "0");
    }

    fn print(&self, cases: u64) {
        let share = |n: u64| n * 100 / cases.max(1);
        println!(
            "  files: {}% small, {}% of long lines, {}% of many lines, {}% that fill a page's bytes",
            share(self.kinds[Kind::Small as usize]),
            share(self.kinds[Kind::Long as usize]),
            share(self.kinds[Kind::Many as usize]),
            share(self.kinds[Kind::Heavy as usize])
        );
        println!(
            "  pages: {}% to the end of the file, {}% the lines asked for, {}% ended by their bytes, {}% past the end, {}% of an empty file",
            share(self.end),
            share(self.lines),
            share(self.bytes),
            share(self.nothing),
            share(self.empty)
        );
        println!("  lines: {}% of pages cut one", share(self.cut));
    }
}

/// Which generator made a case.
#[derive(Clone, Copy)]
enum Kind {
    Small,
    Long,
    Many,
    Heavy,
}

/// How a line ends.
#[derive(Clone, Copy, PartialEq)]
enum Ending {
    Newline,
    Return,
    None,
}

/// A line of a file: its runs, each a character and how many times it
/// comes, and its ending.
#[derive(Clone)]
struct Line {
    runs: Vec<(char, usize)>,
    ending: Ending,
}

/// The letters the oracle reads a run's character by: of one byte, two,
/// three and four, a tab, and a carriage return.
const LETTERS: [(char, char); 6] = [
    ('a', 'a'),
    ('e', 'é'),
    ('w', '世'),
    ('g', '𝄞'),
    ('t', '\t'),
    ('r', '\r'),
];

impl Line {
    /// A line of `bytes` bytes of a character of one byte.
    fn plain(bytes: usize) -> Line {
        Line {
            runs: vec![('a', bytes)],
            ending: Ending::Newline,
        }
    }

    /// The line as the file has it, with its ending.
    fn text(&self) -> String {
        let mut text = String::new();
        for &(letter, times) in &self.runs {
            let (_, c) = LETTERS
                .iter()
                .find(|(l, _)| *l == letter)
                .expect("a run's letter is one of the letters");
            text.extend(std::iter::repeat_n(*c, times));
        }
        text.push_str(match self.ending {
            Ending::Newline => "\n",
            Ending::Return => "\r\n",
            Ending::None => "",
        });
        text
    }

    /// The line as the oracle reads it: its runs joined by `+`, and `;` or
    /// `;;` for its ending.
    fn written(&self) -> String {
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|(letter, times)| format!("{letter}*{times}"))
            .collect();
        let ending = match self.ending {
            Ending::Newline => ";",
            Ending::Return => ";;",
            Ending::None => "",
        };
        format!("{}{ending}", runs.join("+"))
    }
}

/// A file, and the read of it: the line to start from and the most lines;
/// and which generator made it.
#[derive(Clone)]
struct Case {
    start: u64,
    most: usize,
    lines: Vec<Line>,
    kind: Kind,
}

impl Case {
    /// The case made from `seed`: half the time a small file, and the rest
    /// one of long lines, of many lines, or one that fills a page's bytes.
    /// One time in four the last line has no ending.
    fn new(seed: u64) -> Case {
        let mut rng = Rng::seeded(seed);
        let mut case = match rng.below(8) {
            0 => Case::heavy(&mut rng),
            1 => Case::many(&mut rng),
            2 | 3 => Case::long(&mut rng),
            _ => Case::small(&mut rng),
        };
        if let Some(last) = case.lines.last_mut()
            && !last.runs.is_empty()
            && rng.below(4) == 0
        {
            last.ending = Ending::None;
        }
        case
    }

    /// A file of a few lines of a few characters of any of the letters,
    /// some empty, read from a line at, before or past its end.
    fn small(rng: &mut Rng) -> Case {
        let lines: Vec<Line> = (0..rng.below(9))
            .map(|_| {
                let runs = (0..rng.below(3))
                    .map(|_| (LETTERS[rng.below(LETTERS.len())].0, 1 + rng.below(5)))
                    .collect();
                Line {
                    runs,
                    ending: ending(rng),
                }
            })
            .collect();
        Case {
            start: 1 + rng.below(lines.len() + 2) as u64,
            most: around_most(rng, lines.len()),
            lines,
            kind: Kind::Small,
        }
    }

    /// A file of a few lines, most of them at the most bytes a page shows
    /// of a line or a few either side, made of characters of more bytes
    /// than one, so that the cut falls at, before and within a character;
    /// and some many times as long.
    fn long(rng: &mut Rng) -> Case {
        let lines: Vec<Line> = (0..1 + rng.below(6))
            .map(|_| {
                let (letter, c) = LETTERS[rng.below(4)];
                let bytes = match rng.below(8) {
                    0 => rng.below(5 * LINE),
                    1 => rng.below(20),
                    _ => LINE + rng.below(9) - 4,
                };
                let times = bytes / c.len_utf8();
                let before = rng.below(4);
                Line {
                    runs: vec![('a', before), (letter, times), ('a', rng.below(3))],
                    ending: ending(rng),
                }
            })
            .collect();
        Case {
            start: 1 + rng.below(lines.len() + 1) as u64,
            most: around_most(rng, lines.len()),
            lines,
            kind: Kind::Long,
        }
    }

    /// A file of up to two and a half pages of short lines, read from a
    /// line at a page's edge or anywhere, for a page of lines or a line
    /// either side.
    fn many(rng: &mut Rng) -> Case {
        let lines: Vec<Line> = (0..rng.below(5 * PAGE / 2))
            .map(|_| Line::plain(rng.below(4)))
            .collect();
        let start = match rng.below(3) {
            0 => 1,
            1 => (lines.len().saturating_sub(PAGE) + rng.below(3)).max(1),
            _ => 1 + rng.below(lines.len() + 2),
        };
        Case {
            start: start as u64,
            most: PAGE - rng.below(3),
            lines,
            kind: Kind::Many,
        }
    }

    /// A file of lines near the most a page shows of one, more of them
    /// than a page's bytes hold, with the line the page would end at
    /// sized so that the page's bytes fall at their limit or a byte either
    /// side.
    fn heavy(rng: &mut Rng) -> Case {
        let mut lines: Vec<Line> = (0..60 + rng.below(40))
            .map(|_| Line::plain(LINE - 100 + rng.below(100)))
            .collect();
        let start = 1 + rng.below(12);
        let mut taken = 0;
        for (i, line) in lines.iter_mut().enumerate().skip(start - 1) {
            let bytes = line.runs[0].1;
            let entry = (i + 1).to_string().len() + bytes + 2;
            if taken + entry > BYTES {
                // The page takes `taken` before this line: with as many
                // bytes as are left, and one fewer or more, it is the
                // page's last line or the next page's first.
                let wanted = (BYTES - taken + rng.below(3)).saturating_sub(1);
                line.runs[0].1 = wanted.saturating_sub(entry - bytes);
                break;
            }
            taken += entry;
        }
        Case {
            start: start as u64,
            most: PAGE,
            lines,
            kind: Kind::Heavy,
        }
    }

    /// The cases a step smaller than this one: with a half of the lines
    /// left out, down to a sixteenth, or one of them, if they are few;
    /// with a run of half its length, or left out; and from an earlier
    /// line, or of fewer lines.
    fn smaller(&self) -> Vec<Case> {
        let mut smaller = Vec::new();
        let n = self.lines.len();
        let mut without = |from: usize, to: usize| {
            let mut case = self.clone();
            case.lines.drain(from..to);
            smaller.push(case);
        };
        for part in [n / 2, n / 4, n / 8, n / 16] {
            if part > 1 {
                for from in (0..n).step_by(part) {
                    without(from, n.min(from + part));
                }
            }
        }
        if n <= 32 {
            for i in 0..n {
                without(i, i + 1);
            }
            for i in 0..n {
                for j in 0..self.lines[i].runs.len() {
                    let mut case = self.clone();
                    case.lines[i].runs.remove(j);
                    smaller.push(case);
                    let times = self.lines[i].runs[j].1;
                    for fewer in [times / 2, times.saturating_sub(1)] {
                        if fewer < times {
                            let mut case = self.clone();
                            case.lines[i].runs[j].1 = fewer;
                            smaller.push(case);
                        }
                    }
                }
            }
        }
        for start in [self.start / 2, self.start - 1] {
            if (1..self.start).contains(&start) {
                let mut case = self.clone();
                case.start = start;
                smaller.push(case);
            }
        }
        for most in [self.most / 2, self.most - 1] {
            if (1..self.most).contains(&most) {
                let mut case = self.clone();
                case.most = most;
                smaller.push(case);
            }
        }
        // A last line with neither characters nor an ending is no line,
        // and the oracle cannot be asked it.
        smaller.retain(|case| {
            case.lines
                .iter()
                .all(|line| line.ending != Ending::None || !line.runs.is_empty())
                && case
                    .lines
                    .iter()
                    .rev()
                    .skip(1)
                    .all(|line| line.ending != Ending::None)
        });
        smaller
    }

    /// What the code gives of the read, as the oracle writes what the spec
    /// gives, read from the page as the model gets it.
    fn answer(&self) -> String {
        let file: String = self.lines.iter().map(Line::text).collect();
        match page(file.as_bytes(), PATH, self.start, self.most) {
            Ok(text) => told(&text).unwrap_or_else(|| format!("a page with no note read: {text}")),
            Err(e) => format!("failed: {e}"),
        }
    }

    /// The case as the oracle reads it: the line to start from, the most
    /// lines, and each line of the file.
    fn written(&self) -> String {
        let mut line = format!("read {} {}", self.start, self.most);
        for l in &self.lines {
            line.push_str(&format!(" {}", l.written()));
        }
        line.push('\n');
        line
    }
}

/// What the page `text` tells the model, as the oracle writes it: the
/// lines its note says it holds, the file's total, the lines cut, where
/// the next page starts, and a hash of the lines above the note. None if
/// the note is not one the tool writes, or says the page holds another
/// number of lines than it does.
fn told(text: &str) -> Option<String> {
    let (body, note) = match text.rfind('\n') {
        Some(at) => text.split_at(at + 1),
        None => ("", text),
    };
    let held = body.matches('\n').count() as u64;
    let note = note.strip_prefix('[')?.strip_suffix(']')?;
    let mut parts = note.split("; ");
    let first = parts.next()?;
    let (lines, total, next, cut) = if first == format!("{PATH} is empty") {
        ("none".to_string(), 0, "none".to_string(), 0)
    } else if let Some(has) = first.strip_prefix(&format!("{PATH} has ")) {
        let total: u64 = has.split(' ').next()?.parse().ok()?;
        parts.next()?.strip_prefix("nothing from line ")?;
        ("none".to_string(), total, "none".to_string(), 0)
    } else {
        let range = first
            .strip_prefix("lines ")?
            .strip_suffix(&format!(" in {PATH}"))?;
        let (range, total) = range.split_once(" of ")?;
        let (start, end) = range.split_once('–')?;
        let (start, end): (u64, u64) = (start.parse().ok()?, end.parse().ok()?);
        let second = parts.next()?;
        let next = match second.strip_prefix(&format!("next: read {PATH} from line ")) {
            Some(next) => next.parse::<u64>().ok()?.to_string(),
            None if second == "end of file" => "end".to_string(),
            None => return None,
        };
        let cut = match parts.next() {
            Some(cut) => cut.split(' ').next()?.parse().ok()?,
            None => 0,
        };
        if end + 1 - start != held {
            return None;
        }
        (format!("{start}-{end}"), total.parse().ok()?, next, cut)
    };
    if lines == "none" && held != 0 {
        return None;
    }
    Some(format!(
        "lines={lines} total={total} cut={cut} next={next} text={:016x}",
        fnv(body.as_bytes())
    ))
}

/// The FNV-1a hash of `bytes`, in 64 bits, as the oracle hashes a page.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A line's ending: a newline, or one time in six a carriage return and a
/// newline.
fn ending(rng: &mut Rng) -> Ending {
    if rng.below(6) == 0 {
        Ending::Return
    } else {
        Ending::Newline
    }
}

/// The most lines a read of a file of `lines` lines asks for: a page, or
/// as many as the file has or a few either side, and at least one.
fn around_most(rng: &mut Rng, lines: usize) -> usize {
    if rng.below(3) == 0 {
        PAGE
    } else {
        1 + rng.below(lines + 2)
    }
}
