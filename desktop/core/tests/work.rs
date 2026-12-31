//! A whole change, asked for, made and kept as an app has it done, by the
//! messages alone, with a server that plays the model.

#![cfg(target_vendor = "apple")]

use std::{
    env, fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

#[test]
fn discovery_uses_only_the_key_for_that_server_and_does_not_switch_models() {
    let place = Place::new("discovery");
    let setup = |request: Value| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_dwim-desktop"))
            .arg("setup")
            .env_clear()
            .env("HOME", &place.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(request.to_string().as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        assert!(!String::from_utf8_lossy(&output.stdout).contains("test-secret"));
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    assert_eq!(setup(json!({"action":"status"}))["first"], true);
    let cloud = setup(json!({"action":"save", "provider":"vercel",
        "model":"inkling2-mini", "key":"test-secret"}));
    assert_eq!(cloud["first"], false);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        for auth in [true, true, true, false] {
            let (mut stream, _) = listener.accept().unwrap();
            let lines: Vec<_> = BufReader::new(&stream)
                .lines()
                .map_while(Result::ok)
                .take_while(|line| !line.is_empty())
                .collect();
            assert!(lines[0].starts_with("GET /v1/models "));
            assert_eq!(
                lines
                    .iter()
                    .any(|line| line.eq_ignore_ascii_case("authorization: Bearer test-secret")),
                auth
            );
            let body = r#"{"data":[{"id":"alpha"},{"id":"beta"}]}"#;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
    });
    let mut request =
        json!({"action":"discover","url":url,"provider":"endpoint","key":"test-secret"});
    assert_eq!(setup(request.clone())["models"], json!(["alpha", "beta"]));
    assert_eq!(setup(json!({"action":"status"}))["provider"], "vercel");
    request["action"] = json!("save");
    request["model"] = json!("beta");
    assert_eq!(setup(request.clone())["served"], "beta");
    request["key"] = json!("");
    request["reuse"] = json!(true);
    assert_eq!(setup(request.clone())["first"], false);
    request["url"] = json!(format!("{url}/other"));
    assert!(setup(request.clone())["error"].is_string());
    request["url"] = json!(url);
    request["reuse"] = json!(false);
    request["model"] = json!("missing");
    assert!(setup(request)["error"].is_string());
    assert_eq!(setup(json!({"action":"status"}))["served"], "beta");
    server.join().unwrap();
}

#[test]
fn a_change_reaches_the_project_only_once_kept() {
    let place = Place::new("kept");
    let outside = place.project().join("escaped");
    let mut core = Core::start(
        &place,
        vec![
            code("read('main.rs'); write('made.txt', 'made\\n')"),
            // By Python itself, and by a command.
            code(&format!("open({outside:?}, 'w')")),
            code(&format!("sh(\"echo no > '{}'\")", outside.display())),
        ],
    );
    core.send(json!({"type": "open", "dir": place.project()}));
    core.until("map");
    core.send(json!({"type": "ask", "text": "Make the file."}));
    let read = core.until_event(&["doing"]);
    assert_eq!(read["what"], "Running code");
    assert_eq!(core.until_event(&["doing"])["file"], "main.rs");
    let over = core.until_event(&["over", "failed"]);
    assert_eq!(over["type"], "over", "{over}");
    let map = core.until("map");
    assert_eq!(changed(&map), ["made.txt"], "{map}");
    assert!(!place.project().join("made.txt").exists());
    assert!(!outside.exists(), "the agent wrote outside its copy");

    core.send(json!({"type": "keep", "work": map["work"]}));
    assert_eq!(core.until("closed")["kept"], 1);
    let made = fs::read_to_string(place.project().join("made.txt"));
    assert_eq!(made.unwrap(), "made\n");
}

#[test]
fn a_result_the_user_changes_comes_true() {
    let place = Place::new("result");
    fs::write(place.project().join("say.sh"), "echo one\necho two\n").unwrap();
    let mut core = Core::start(&place, vec![code("edit('say.sh', 'two', 'three')")]);
    core.send(json!({"type": "open", "dir": place.project()}));
    core.until("map");
    core.send(json!({"type": "ask", "text": "Show it."}));
    let printed = core.until_result();
    let states = |result: &Value| -> Vec<(String, String)> {
        let rows = result["rows"].as_array().unwrap().iter();
        let text = |value: &Value| value.as_str().unwrap().to_string();
        rows.map(|row| (text(&row["state"]), text(&row["text"])))
            .collect()
    };
    let is = |state: &str, text: &str| (state.to_string(), text.to_string());
    assert_eq!(states(&printed), [is("same", "one"), is("same", "two")]);
    core.send(json!({"type": "want", "work": printed["work"], "text": "one\nthree"}));
    let rows = [is("same", "one"), is("true", "three")];
    let came_true = (0..8).any(|_| states(&core.until_result()) == rows);
    assert!(came_true, "it never printed what was wanted");
    let project = fs::read_to_string(place.project().join("say.sh"));
    assert_eq!(project.unwrap(), "echo one\necho two\n");
}

#[test]
fn the_first_file_in_an_empty_folder_can_be_kept() {
    let place = Place::new("empty");
    let project = place.project();
    fs::remove_dir_all(&project).unwrap();
    fs::create_dir(&project).unwrap();
    let mut core = Core::start(&place, vec![code("write('main.py', 'print(42)\\n')")]);
    core.send(json!({"type": "open", "dir": project}));
    core.until("map");
    core.send(json!({"type": "ask", "text": "Make the file."}));
    let over = core.until_event(&["over", "failed"]);
    assert_eq!(over["type"], "over", "{over}");
    let map = core.until("map");
    assert!(!project.join("main.py").exists());
    core.send(json!({"type": "keep", "work": map["work"]}));
    assert_eq!(core.until("closed")["kept"], 1);
    assert_eq!(
        fs::read_to_string(project.join("main.py")).unwrap(),
        "print(42)\n"
    );
}

#[test]
fn a_folder_without_git_is_worked_in_and_left_without_git() {
    let place = Place::new("plain");
    let project = place.project();
    fs::remove_dir_all(project.join(".git")).unwrap();
    fs::create_dir(project.join(".runs")).unwrap();
    fs::write(project.join(".runs/log"), "a run\n").unwrap();
    let mut core = Core::start(
        &place,
        vec![
            code("write('made.txt', read('.runs/log'))"),
            code("open('.runs/log', 'w')"),
        ],
    );
    core.send(json!({"type": "open", "dir": project}));
    let map = core.until("map");
    assert_eq!(map["tracked"], false);
    assert_eq!(changed(&map), [""; 0]);
    core.send(json!({"type": "ask", "text": "Make the file."}));
    let over = core.until_event(&["over", "failed"]);
    assert_eq!(over["type"], "over", "{over}");
    let map = core.until("map");
    assert_eq!(changed(&map), ["made.txt"], "{map}");
    core.send(json!({"type": "keep", "work": map["work"]}));
    assert_eq!(core.until("closed")["kept"], 1);
    assert!(project.join("made.txt").exists());
    assert_eq!(
        fs::read_to_string(project.join(".runs/log")).unwrap(),
        "a run\n"
    );
    assert!(!project.join(".git").exists());
}

#[test]
fn work_is_there_after_the_app_was_quit_and_gone_once_discarded() {
    let place = Place::new("left");
    let calls = || {
        vec![
            code("write('made.txt', 'made\\n')"),
            code("sh('sleep 600')"),
        ]
    };
    let mut core = Core::start(&place, calls());
    core.send(json!({"type": "open", "dir": place.project()}));
    core.until("map");
    core.send(json!({"type": "ask", "text": "Make the file."}));
    while core.until_event(&["doing"])["kind"] != "run" {}
    let work = core.work.clone();
    core.send(json!({"type": "stop", "work": work}));
    let since = Instant::now();
    assert_eq!(core.until_event(&["over"])["stopped"], true);
    assert!(since.elapsed() < Duration::from_secs(10));
    drop(core);

    let mut core = Core::start(&place, calls());
    core.send(json!({"type": "open", "dir": place.project()}));
    let work = core.until("work");
    assert_eq!(work["asked"], "Make the file.");
    assert_eq!(work["working"], false);
    let files = core.until("changed")["files"].take();
    assert_eq!(files["made.txt"]["added"], 1, "{files}");
    core.send(json!({"type": "show", "work": work["work"]}));
    assert_eq!(changed(&core.until("map")), ["made.txt"]);
    core.send(json!({"type": "discard", "work": work["work"]}));
    assert_eq!(core.until("closed")["kept"], Value::Null);
    assert_eq!(changed(&core.until("map")), [""; 0]);
    assert!(!place.project().join("made.txt").exists());
}

#[test]
fn two_works_go_on_at_once_and_each_is_kept_on_its_own() {
    let place = Place::new("two");
    let mut core = Core::start(
        &place,
        vec![code(
            "import os, time\n\
             write('made-' + str(os.getpid()) + '.txt', 'made\\n')\n\
             time.sleep(3)",
        )],
    );
    core.send(json!({"type": "open", "dir": place.project()}));
    core.until("map");
    core.send(json!({"type": "ask", "text": "Make the file."}));
    let first = core.until("work")["work"].take();
    core.send(json!({"type": "ask", "text": "Make the file. Again."}));
    let mut second = first.clone();
    let (mut under_way, mut most, mut over) = (vec![], 0, 0);
    while over < 2 {
        let message = core.next();
        assert!(message["type"] != "failed", "{message}");
        if message["type"] == "work" && message["work"] != first {
            second = message["work"].clone();
        }
        match message["event"]["type"].as_str() {
            Some("doing") if !under_way.contains(&message["work"]) => {
                under_way.push(message["work"].clone());
            }
            Some("over") => {
                under_way.retain(|work| *work != message["work"]);
                over += 1;
            }
            Some("failed") => panic!("{message}"),
            _ => {}
        }
        most = most.max(under_way.len());
    }
    assert_ne!(first, second);
    assert_eq!(most, 2, "one waited for the other");

    core.send(json!({"type": "show", "work": first}));
    let map = loop {
        let map = core.until("map");
        if map["work"] == first {
            break map;
        }
    };
    assert_eq!(changed(&map).len(), 1, "{map}");
    for work in [&second, &first] {
        core.send(json!({"type": "keep", "work": work}));
        let closed = core.until("closed");
        assert_eq!((&closed["work"], &closed["kept"]), (work, &json!(1)));
    }
    let made = fs::read_dir(place.project()).unwrap();
    let made = made.filter(|file| {
        let name = file.as_ref().unwrap().file_name();
        name.to_string_lossy().starts_with("made-")
    });
    assert_eq!(made.count(), 2);
}

/// A home directory, and a project in it.
struct Place(PathBuf);

impl Place {
    fn new(name: &str) -> Self {
        let top = env::temp_dir().join(format!("dwim-work-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&top);
        fs::create_dir_all(top.join("project")).unwrap();
        let place = Self(top.canonicalize().unwrap());
        fs::write(place.project().join("main.rs"), "fn main() {}\n").unwrap();
        for args in [
            &["init", "-q"][..],
            &["add", "-A"],
            &[
                "-c",
                "user.name=a",
                "-c",
                "user.email=a@a",
                "commit",
                "-qm",
                "a",
            ],
        ] {
            let mut git = Command::new("git");
            git.arg("-C").arg(place.project()).args(args);
            assert!(git.status().unwrap().success());
        }
        place
    }

    fn project(&self) -> PathBuf {
        self.0.join("project")
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The core, started as an app starts it.
struct Core {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
    /// The last work that something was said of.
    work: Value,
}

impl Core {
    /// Starts it with a model that makes `calls`, one a turn, and then says
    /// that it is done.
    fn start(place: &Place, calls: Vec<Value>) -> Self {
        let url = model(calls);
        let config = json!({"endpoint": {"url": url}}).to_string();
        for dir in ["Library/Application Support/dwim", ".config/dwim"] {
            let dir = place.0.join(dir);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.json"), &config).unwrap();
        }
        let mut child = Command::new(env!("CARGO_BIN_EXE_dwim-desktop"))
            .arg("serve")
            .env("HOME", &place.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        Self {
            input: child.stdin.take(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            work: Value::Null,
        }
    }

    fn send(&mut self, request: Value) {
        writeln!(self.input.as_mut().unwrap(), "{request}").unwrap();
    }

    fn next(&mut self) -> Value {
        let mut line = String::new();
        let read = self.output.read_line(&mut line).unwrap();
        assert_ne!(read, 0, "the core ended");
        let message: Value = serde_json::from_str(&line).unwrap();
        if message["work"].is_string() {
            self.work = message["work"].clone();
        }
        message
    }

    /// The next message of the type `kind`.
    fn until(&mut self, kind: &str) -> Value {
        loop {
            let message = self.next();
            assert!(message["type"] != "failed", "{message}");
            if message["type"] == kind {
                return message;
            }
        }
    }

    /// What the command of a work printed, once it has ended.
    fn until_result(&mut self) -> Value {
        loop {
            let result = self.until("result");
            if result["running"] == false && result["rows"] != json!([]) {
                return result;
            }
        }
    }

    /// The next thing the agent does that is one of `kinds`.
    fn until_event(&mut self, kinds: &[&str]) -> Value {
        loop {
            let event = self.until("agent")["event"].take();
            if kinds.iter().any(|kind| event["type"] == *kind) {
                return event;
            }
        }
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        drop(self.input.take());
        let _ = self.child.wait();
    }
}

/// A call of the `python` tool with `code`, as a model's host sends it.
fn code(code: &str) -> Value {
    let (name, arguments) = ("python", json!({"code": code}));
    json!({"tool_calls": [{
        "index": 0, "id": name, "type": "function",
        "function": {"name": name, "arguments": arguments.to_string()},
    }]})
}

/// Starts a server that plays a model which makes `calls`, and returns
/// where it is.
fn model(calls: Vec<Value>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        for stream in listener.incoming().map_while(Result::ok) {
            let calls = calls.clone();
            thread::spawn(move || answer(stream, &calls));
        }
    });
    url
}

fn answer(mut stream: TcpStream, calls: &[Value]) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let (mut head, mut length) = (String::new(), 0);
    while !head.ends_with("\r\n\r\n") {
        let start = head.len();
        if reader.read_line(&mut head).unwrap_or(0) == 0 {
            return;
        }
        let line = head[start..].to_ascii_lowercase();
        if let Some(value) = line.strip_prefix("content-length:") {
            length = value.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    let (kind, text) = if head.starts_with("GET") {
        ("application/json", listing())
    } else {
        ("text/event-stream", reply(&body, calls))
    };
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{text}",
        text.len()
    );
}

fn listing() -> String {
    json!({"data": [{"id": "qwen4-35b-a3b", "max_model_len": 65536}]}).to_string()
}

/// The call that follows on the ones that have a result in the request, or
/// that it is done.
fn reply(body: &[u8], calls: &[Value]) -> String {
    let request: Value = serde_json::from_slice(body).unwrap_or_default();
    let messages = request["messages"].to_string();
    let asked = ["Make the file.", "The user typed over"]
        .iter()
        .any(|text| messages.contains(text));
    let done = request["messages"].as_array().map_or(0, |messages| {
        messages.iter().filter(|m| m["role"] == "tool").count()
    });
    let call = calls.get(done).filter(|_| asked).cloned();
    let end = if call.is_some() { "tool_calls" } else { "stop" };
    let say = if messages.contains("Show it.") {
        "Done.\n\n```show\nsh say.sh\n```"
    } else {
        "Done."
    };
    let delta = call.unwrap_or_else(|| json!({"content": say}));
    let part = json!({"choices": [{"index": 0, "delta": delta, "finish_reason": null}]});
    let last = json!({
        "choices": [{"index": 0, "delta": {}, "finish_reason": end}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    });
    format!("data: {part}\n\ndata: {last}\n\ndata: [DONE]\n\n")
}

/// The files that `map` says have changed.
fn changed(map: &Value) -> Vec<&str> {
    let parts = map["parts"].as_array().unwrap();
    parts
        .iter()
        .flat_map(|part| part["files"].as_array().unwrap())
        .filter(|file| file["change"].is_object())
        .map(|file| file["id"].as_str().unwrap())
        .collect()
}
