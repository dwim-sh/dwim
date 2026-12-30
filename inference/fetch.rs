//! Downloading the model's files into the Hugging Face cache, resuming what
//! an interrupted run left, and taking a file only if it is the one pinned:
//! its content has the digest the model's weights name it by.

use std::{
    fs::{self, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    thread,
    time::Duration,
};

use ring::digest::{Context, SHA1_FOR_LEGACY_USE_ONLY, SHA256};

use crate::{
    inference::Result,
    model::{File, Weights, hub},
    sys,
};

/// How long a partial download can go without being written to before it is
/// taken for the leftover of an interrupted run, to be resumed, rather than
/// the work of another run still in progress, to be waited for.
const STALE: Duration = Duration::from_secs(60);

/// How far along the download of one of a model's files is.
#[derive(Clone, Copy, Debug)]
pub struct Download {
    pub file: &'static str,
    /// Bytes downloaded so far.
    pub done: u64,
    /// Size of the file, if the server said, and always once the file is
    /// complete: the last report of a file has `total == Some(done)`.
    pub total: Option<u64>,
}

/// Downloads the files of `weights` into `dir`, their snapshot in the
/// cache, skipping any that are already there, and reporting progress on
/// each one as it comes in. A file's content goes in the repository's blobs,
/// named by its digest, and the file in the snapshot is a link to it, as
/// the cache's other users lay them out; a blob one of them downloaded is
/// linked to without downloading it again.
pub fn fetch(weights: &Weights, dir: &Path, mut progress: impl FnMut(Download)) -> Result<()> {
    let blobs = hub::blobs_dir(weights.repo).ok_or("cannot determine the home directory")?;
    for file in weights.files {
        let path = dir.join(file.name);
        if path.exists() {
            continue;
        }
        let blob = blobs.join(file.digest);
        if !blob.exists() {
            if hub::offline() {
                return Err("the model is not downloaded, and HF_HUB_OFFLINE is set: \
                            run `dwim --download` where there is network"
                    .into());
            }
            fs::create_dir_all(&blobs)?;
            download(weights, file, &blob, &mut progress)?;
        }
        fs::create_dir_all(path.parent().unwrap_or(dir))?;
        // A link left pointing at a blob that was removed is replaced.
        if fs::symlink_metadata(&path).is_ok() {
            fs::remove_file(&path)?;
        }
        sys::fs::link_file(&hub::blob_link(file.name, file.digest), &path)?;
    }
    Ok(())
}

/// Downloads `file`, one of the files of `weights`, to `blob`.
///
/// The file is written under an `.incomplete` name, as the cache's other
/// users write theirs, and renamed into place once complete, so an
/// interrupted download never looks like a finished one. A partial file
/// another run is still writing is waited for; one nobody is writing is
/// picked up where it left off, which matters for a model of several
/// gigabytes on a slow link. It is renamed only if it is the file pinned.
fn download(
    weights: &Weights,
    file: &File,
    blob: &Path,
    progress: &mut impl FnMut(Download),
) -> Result<()> {
    let partial = blob.with_file_name(format!("{}.incomplete", file.digest));
    let mut done = loop {
        match fs::metadata(&partial) {
            Ok(meta) if meta.modified()?.elapsed().is_ok_and(|age| age < STALE) => {
                progress(Download {
                    file: file.name,
                    done: meta.len(),
                    total: None,
                });
                thread::sleep(Duration::from_secs(2));
                if blob.exists() {
                    return Ok(());
                }
            }
            Ok(meta) => break meta.len(),
            Err(_) => break 0,
        }
    };
    progress(Download {
        file: file.name,
        done,
        total: None,
    });
    let mut request = ureq::get(&hub::url(weights.repo, weights.revision, file.name));
    if done > 0 {
        request = request.header("Range", &format!("bytes={done}-"));
    }
    let response = request.call()?;
    // A server that ignores the range sends the whole file, from the start.
    if done > 0 && response.status() != 206 {
        done = 0;
    }
    let result = save(response, &partial, done, file.name, progress);
    if result.is_err() {
        // Left for the next run to resume, unless nothing arrived.
        if fs::metadata(&partial).is_ok_and(|meta| meta.len() == 0) {
            let _ = fs::remove_file(&partial);
        }
    }
    result?;
    accept(file, &partial, blob)
}

/// Makes `partial`, the whole of what was downloaded for `file`, the blob
/// at `blob`, if its content has the digest the file is pinned by. A file
/// is complete by its length long before it is known to be the right one:
/// a download cut and resumed from another server's copy, a partial file
/// something else wrote to, or a server that sends another file, all have
/// the length asked for. What does not have the digest is removed, since
/// resuming it could only end the same way, and the next run downloads the
/// file from its start.
fn accept(file: &File, partial: &Path, blob: &Path) -> Result<()> {
    let found = digest(partial, file.digest)?;
    if found != file.digest {
        let _ = fs::remove_file(partial);
        return Err(format!(
            "{}: what was downloaded is not the file dwim runs: its digest is {found}, not {}. \
             It was removed: run again to download it from the start",
            file.name, file.digest
        )
        .into());
    }
    fs::rename(partial, blob)?;
    Ok(())
}

/// The digest of the file at `path` of the kind `pinned` is, in hex: the
/// SHA-256 of its content, as a file in LFS storage is named, or where
/// `pinned` is as long as a SHA-1, the git blob SHA-1, which is of the
/// content after a header with its length.
fn digest(path: &Path, pinned: &str) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut context = if pinned.len() == 40 {
        let mut context = Context::new(&SHA1_FOR_LEGACY_USE_ONLY);
        context.update(format!("blob {}\0", file.metadata()?.len()).as_bytes());
        context
    } else {
        Context::new(&SHA256)
    };
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        context.update(&buf[..n]);
    }
    let digest = context.finish();
    Ok(digest
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Writes the body of a response to `partial` from `done` bytes in, which
/// it holds already, reporting progress.
fn save(
    response: ureq::http::Response<ureq::Body>,
    partial: &Path,
    mut done: u64,
    file: &'static str,
    progress: &mut impl FnMut(Download),
) -> Result<()> {
    let total = response
        .headers()
        .get("content-length")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .map(|length| done + length);
    let mut reader = response.into_body().into_reader();
    let mut writer = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(partial)?;
    writer.set_len(done)?;
    writer.seek(SeekFrom::Start(done))?;
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n])?;
        done += n as u64;
        if Some(done) != total {
            progress(Download { file, done, total });
        }
    }
    if let Some(total) = total
        && done != total
    {
        return Err(format!("{file}: got {done} of {total} bytes").into());
    }
    progress(Download {
        file,
        done,
        total: Some(done),
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// A directory of the test's own with `content` downloaded into it as
    /// a partial file, and where its blob would go.
    fn downloaded(name: &str, content: &str) -> (PathBuf, PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("dwim-fetch-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (partial, blob) = (dir.join("blob.incomplete"), dir.join("blob"));
        fs::write(&partial, content).unwrap();
        (dir, partial, blob)
    }

    #[test]
    fn takes_a_download_with_the_pinned_digest() {
        // `printf 'hello\n' | sha256sum`, and `| git hash-object --stdin`.
        for (name, digest) in [
            (
                "lfs",
                "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03",
            ),
            ("git", "ce013625030ba8dba906f756967f9e9ca394464a"),
        ] {
            let (dir, partial, blob) = downloaded(name, "hello\n");
            let file = File {
                name,
                digest,
                size: 6,
            };
            let accepted = accept(&file, &partial, &blob);
            let kept = fs::read_to_string(&blob);
            fs::remove_dir_all(&dir).unwrap();

            assert!(accepted.is_ok(), "{name}: {:?}", accepted.err());
            assert_eq!(kept.unwrap(), "hello\n");
        }
    }

    #[test]
    fn refuses_a_download_of_the_right_length_with_other_content() {
        let (dir, partial, blob) = downloaded("other", "jello\n");
        let file = File {
            name: "model.gguf",
            digest: "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03",
            size: 6,
        };
        let error = accept(&file, &partial, &blob).unwrap_err().to_string();
        let (left, kept) = (partial.exists(), blob.exists());
        fs::remove_dir_all(&dir).unwrap();

        assert!(error.contains("model.gguf"), "{error}");
        assert!(
            !kept,
            "the blob was made of a file that is not the one pinned"
        );
        assert!(!left, "the partial file was left to be resumed");
    }
}
