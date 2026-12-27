//! Where things are on the map: the parts, near the ones they use and
//! apart from each other, and in each part its files, by size.

use std::cmp::Reverse;

use crate::project::{File, Link, Part};

/// Least room between two parts, which has the name of the lower one.
const GAP: f64 = 30.0;

/// How much further apart two parts are for being one over the other. What
/// a window has left for the map is about twice as wide as it is tall.
const TALL: f64 = 2.2;

/// How finely places for a part are tried.
const STEP: f64 = 15.0;

/// Places the `parts` and the files in them. A part or a file that is in
/// `last` stays where it was.
pub fn lay_out(parts: &mut [Part], links: &[Link], last: &[Part]) {
    for part in parts.iter_mut() {
        if let Some(was) = last.iter().find(|was| was.id == part.id) {
            part.frame = was.frame;
            stay(&mut part.files, &was.files);
            continue;
        }
        let width = (96.0 + 1.75 * (part.lines as f64).sqrt()).max(150.0);
        part.frame = [0.0, 0.0, width, width * 0.74];
        part.files.sort_by_key(|file| Reverse(file.lines));
        tile(&mut part.files, [0.0, 0.0, 1.0, 1.0]);
    }
    let still = |part: &Part| last.iter().any(|was| was.id == part.id);
    place(parts, links, still);
}

/// Leaves the `files` that are in `last` where they were. A new one gets a
/// share of the file that has the most room, so that no other moves.
fn stay(files: &mut [File], last: &[File]) {
    let mut placed: Vec<usize> = Vec::new();
    for (at, file) in files.iter_mut().enumerate() {
        if let Some(was) = last.iter().find(|was| was.id == file.id) {
            file.frame = was.frame;
            placed.push(at);
        }
    }
    if placed.is_empty() {
        files.sort_by_key(|file| Reverse(file.lines));
        tile(files, [0.0, 0.0, 1.0, 1.0]);
        return;
    }
    for at in 0..files.len() {
        if placed.contains(&at) {
            continue;
        }
        let area = |at: usize| files[at].frame[2] * files[at].frame[3];
        let Some(largest) = placed
            .iter()
            .copied()
            .max_by(|a, b| area(*a).total_cmp(&area(*b)))
        else {
            return;
        };
        let [x, y, w, h] = files[largest].frame;
        (files[largest].frame, files[at].frame) = if w * 1.35 > h {
            let kept = w * 0.65;
            ([x, y, kept, h], [x + kept, y, w - kept, h])
        } else {
            let kept = h * 0.65;
            ([x, y, w, kept], [x, y + kept, w, h - kept])
        };
        placed.push(at);
    }
}

/// Gives each part that does not stay `still` a place, the largest first:
/// of the places clear of the parts before it, the one closest to the
/// parts it is linked to and to the middle.
fn place(parts: &mut [Part], links: &[Link], still: impl Fn(&Part) -> bool) {
    let (stay, mut order): (Vec<usize>, Vec<usize>) =
        (0..parts.len()).partition(|&at| still(&parts[at]));
    order.sort_by_key(|&at| Reverse(parts[at].lines));
    let linked = |a: &str, b: &str| {
        links
            .iter()
            .any(|link| (link.from == a && link.to == b) || (link.from == b && link.to == a))
    };
    let mut placed: Vec<(usize, [f64; 4])> =
        stay.into_iter().map(|at| (at, parts[at].frame)).collect();
    for at in order {
        let [_, _, w, h] = parts[at].frame;
        let friends: Vec<(f64, f64)> = placed
            .iter()
            .filter(|(other, _)| linked(&parts[at].id, &parts[*other].id))
            .map(|(_, frame)| middle(frame))
            .collect();
        let reach: f64 = placed
            .iter()
            .map(|(_, f)| f[0].abs().max((f[0] + f[2]).abs()).max((f[1] + f[3]).abs()))
            .fold(0.0, f64::max)
            + w
            + GAP * 2.0;
        let steps = (reach / STEP) as i32;
        let mut best: Option<(f64, [f64; 4])> = None;
        for row in -steps..=steps {
            for column in -steps..=steps {
                let (x, y) = (column as f64 * STEP, row as f64 * STEP);
                let frame = [x - w / 2.0, y - h / 2.0, w, h];
                let away = |(u, v): (f64, f64)| (x - u).hypot((y - v) * TALL);
                let cost = away((0.0, 0.0)) + friends.iter().map(|f| away(*f)).sum::<f64>() * 0.4;
                if best.is_none_or(|(least, _)| cost < least)
                    && placed.iter().all(|(_, other)| clear(&frame, other))
                {
                    best = Some((cost, frame));
                }
            }
        }
        if let Some((_, frame)) = best {
            placed.push((at, frame));
        }
    }
    for (at, frame) in placed {
        parts[at].frame = frame;
    }
}

fn middle(frame: &[f64; 4]) -> (f64, f64) {
    (frame[0] + frame[2] / 2.0, frame[1] + frame[3] / 2.0)
}

fn clear(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] + a[2] + GAP <= b[0]
        || b[0] + b[2] + GAP <= a[0]
        || a[1] + a[3] + GAP <= b[1]
        || b[1] + b[3] + GAP <= a[1]
}

/// Divides `frame` among `files`, largest first, each with room by its
/// lines, though never so little that it cannot be seen, nor so much, as
/// a generated file of thousands of lines would have, that the others
/// cannot.
fn tile(files: &mut [File], frame: [f64; 4]) {
    let room = |file: &File| {
        let lines = (file.lines as f64).min(2500.0);
        (lines.sqrt() * 9.0).max(lines * 0.55).max(40.0)
    };
    match files {
        [] => {}
        [file] => file.frame = frame,
        _ => {
            let total: f64 = files.iter().map(room).sum();
            let (mut taken, mut count) = (0.0, 0);
            while count < files.len() - 1
                && (count == 0 || taken + room(&files[count]) / 2.0 < total / 2.0)
            {
                taken += room(&files[count]);
                count += 1;
            }
            let share = taken / total;
            let [x, y, w, h] = frame;
            let (first, second) = files.split_at_mut(count);
            // Parts are wider than tall, so equal sides here are not.
            if w * 1.35 > h {
                tile(first, [x, y, w * share, h]);
                tile(second, [x + w * share, y, w * (1.0 - share), h]);
            } else {
                tile(first, [x, y, w, h * share]);
                tile(second, [x, y + h * share, w, h * (1.0 - share)]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(id: &str, lines: &[usize]) -> Part {
        Part {
            id: id.to_string(),
            name: id.to_string(),
            lines: lines.iter().sum(),
            frame: [0.0; 4],
            files: lines
                .iter()
                .map(|&lines| File {
                    id: String::new(),
                    name: String::new(),
                    lines,
                    about: None,
                    change: None,
                    gone: false,
                    frame: [0.0; 4],
                })
                .collect(),
        }
    }

    #[test]
    fn parts_are_apart() {
        let mut parts: Vec<Part> = (0..20)
            .map(|i| part(&format!("p{i}"), &[100 * (i + 1), 50]))
            .collect();
        let links = [Link {
            from: "p0".to_string(),
            to: "p19".to_string(),
            new: false,
        }];
        lay_out(&mut parts, &links, &[]);
        for (i, a) in parts.iter().enumerate() {
            for b in &parts[..i] {
                assert!(clear(&a.frame, &b.frame), "{} on {}", a.id, b.id);
            }
        }
    }

    #[test]
    fn what_was_on_the_map_stays_in_its_place() {
        let named = |id: &str, files: &[(&str, usize)]| {
            let lines: Vec<usize> = files.iter().map(|(_, lines)| *lines).collect();
            let mut part = part(id, &lines);
            for (file, (name, _)) in part.files.iter_mut().zip(files) {
                file.id = name.to_string();
            }
            part
        };
        let mut before = [
            named("a", &[("x", 900), ("y", 300)]),
            named("b", &[("z", 50)]),
        ];
        lay_out(&mut before, &[], &[]);
        let mut after = [
            named("a", &[("x", 20), ("new", 40), ("y", 5000)]),
            named("b", &[("z", 50)]),
            named("c", &[("w", 700)]),
        ];
        lay_out(&mut after, &[], &before);
        assert_eq!(after[0].frame, before[0].frame);
        assert_eq!(after[1].frame, before[1].frame);
        assert!(clear(&after[2].frame, &after[0].frame) && clear(&after[2].frame, &after[1].frame));
        let frame =
            |part: &Part, id: &str| part.files.iter().find(|file| file.id == id).unwrap().frame;
        assert_eq!(frame(&after[0], "y"), frame(&before[0], "y"));
        let area: f64 = after[0].files.iter().map(|f| f.frame[2] * f.frame[3]).sum();
        assert!((area - 1.0).abs() < 1e-9, "{area}");
    }

    #[test]
    fn files_fill_their_part_and_do_not_overlap() {
        let mut one = [part("a", &[900, 400, 80, 3, 0, 0, 12])];
        lay_out(&mut one, &[], &[]);
        let frames: Vec<[f64; 4]> = one[0].files.iter().map(|file| file.frame).collect();
        let area: f64 = frames.iter().map(|f| f[2] * f[3]).sum();
        assert!((area - 1.0).abs() < 1e-9, "{area}");
        assert!(frames.iter().all(|f| f[2] > 0.0 && f[3] > 0.0));
    }
}
