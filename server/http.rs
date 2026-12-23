//! As much of HTTP/1.1 as the server speaks: a request read off a
//! connection, and its answer written to it, either whole, as JSON, or as
//! a stream of server-sent events. A connection carries one request, and
//! is closed after its answer.

use std::{
    io::{self, BufRead, Read, Write},
    net::{Shutdown, TcpStream},
};

use serde_json::{Value, json};

/// Most bytes of a request's line and headers, and of its body: more than
/// a conversation that fills the largest context comes to.
const MAX_HEAD: usize = 64 * 1024;
const MAX_BODY: usize = 256 * 1024 * 1024;

/// A request: what it asks for, of what, and what it carries.
#[derive(Debug)]
pub struct Request {
    pub method: String,
    /// The path asked for, without a query.
    pub path: String,
    /// Whether a page in a browser makes the request: one has no business
    /// with the server, and may be of a site that is not the user's.
    pub from_page: bool,
    pub body: Vec<u8>,
}

/// Why a request could not be read: the status to answer it with, and
/// what was wrong with it.
#[derive(Debug)]
pub struct Refused(pub u16, pub String);

impl Request {
    /// Reads a request from `reader`, telling a client that waits to be
    /// told to send its body to go on, on `writer`. Nothing if the
    /// connection closed before it made one.
    pub fn read(
        reader: &mut impl BufRead,
        writer: &mut impl Write,
    ) -> Result<Option<Self>, Refused> {
        let gone = |_| Refused(400, "the request was cut short".to_string());
        let mut line = String::new();
        if reader
            .by_ref()
            .take(MAX_HEAD as u64)
            .read_line(&mut line)
            .map_err(gone)?
            == 0
        {
            return Ok(None);
        }
        let mut parts = line.split_whitespace();
        let (Some(method), Some(target), Some(version)) =
            (parts.next(), parts.next(), parts.next())
        else {
            return Err(Refused(400, "not an HTTP request".to_string()));
        };
        if !version.starts_with("HTTP/1.") {
            return Err(Refused(505, format!("{version} is not spoken here")));
        }
        let (method, path) = (
            method.to_string(),
            target.split('?').next().unwrap_or(target).to_string(),
        );
        let (mut length, mut from_page, mut waits, mut read) = (0, false, false, line.len());
        loop {
            line.clear();
            let n = reader
                .by_ref()
                .take((MAX_HEAD - read.min(MAX_HEAD)) as u64 + 1)
                .read_line(&mut line)
                .map_err(gone)?;
            read += n;
            if n == 0 || read > MAX_HEAD {
                return Err(Refused(
                    431,
                    "the request's headers are too long".to_string(),
                ));
            }
            let header = line.trim_end();
            if header.is_empty() {
                break;
            }
            let Some((name, value)) = header.split_once(':') else {
                continue;
            };
            let value = value.trim();
            match name.trim().to_ascii_lowercase().as_str() {
                "content-length" => {
                    length = value
                        .parse()
                        .map_err(|_| Refused(400, "the request's length is not a number".into()))?;
                }
                "transfer-encoding" => {
                    return Err(Refused(
                        411,
                        "a request says how long its body is, in Content-Length".to_string(),
                    ));
                }
                "origin" => from_page = true,
                "expect" => waits = value.eq_ignore_ascii_case("100-continue"),
                _ => {}
            }
        }
        if length > MAX_BODY {
            return Err(Refused(413, "the request is too long".to_string()));
        }
        if waits && length > 0 {
            let _ = writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).map_err(gone)?;
        Ok(Some(Self {
            method,
            path,
            from_page,
            body,
        }))
    }

    /// The request's body as JSON, of the type asked for.
    pub fn json<T: serde::de::DeserializeOwned>(&self) -> Result<T, Refused> {
        serde_json::from_slice(&self.body)
            .map_err(|e| Refused(400, format!("the request's body is not as expected: {e}")))
    }
}

/// Where a request's answer is written: whole, with [`Answer::json`] or
/// [`Answer::error`], or an event at a time, with [`Answer::event`], which
/// starts the stream the first time. An answer once ended takes no more.
pub struct Answer {
    stream: TcpStream,
    streaming: bool,
    ended: bool,
}

impl Answer {
    /// The answer to the request made on `stream`.
    pub fn new(stream: TcpStream) -> Self {
        Self {
            stream,
            streaming: false,
            ended: false,
        }
    }

    /// Whether the answer has begun as a stream of events: an error from
    /// then on is an event of the stream, since its status is sent.
    pub fn streaming(&self) -> bool {
        self.streaming
    }

    /// Answers with `body` and `status`, and ends the answer.
    pub fn json(&mut self, status: u16, body: &Value) -> io::Result<()> {
        if self.ended || self.streaming {
            return Ok(());
        }
        let body = body.to_string();
        let head = format!(
            "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            reason(status),
            body.len()
        );
        let written = self
            .stream
            .write_all(head.as_bytes())
            .and_then(|()| self.stream.write_all(body.as_bytes()));
        self.end();
        written
    }

    /// Answers that the request failed, as the OpenAI API says so: with
    /// `status`, or as an event if the answer is a stream already. Ends
    /// the answer.
    pub fn error(&mut self, status: u16, message: &str) -> io::Result<()> {
        let kind = match status {
            400..=499 => "invalid_request_error",
            _ => "server_error",
        };
        let body = json!({ "error": { "message": message, "type": kind, "code": status } });
        if self.streaming {
            let written = self.event(&body);
            self.end();
            return written;
        }
        self.json(status, &body)
    }

    /// Writes an event of the stream, which this starts if it is the
    /// first.
    pub fn event(&mut self, data: &Value) -> io::Result<()> {
        self.line(&data.to_string())
    }

    /// Writes the event that ends a stream, as the OpenAI API ends one,
    /// and ends the answer.
    pub fn done(&mut self) -> io::Result<()> {
        let written = self.line("[DONE]");
        self.end();
        written
    }

    /// Ends the answer: the connection closes.
    pub fn end(&mut self) {
        if !self.ended {
            self.ended = true;
            let _ = self.stream.flush();
            let _ = self.stream.shutdown(Shutdown::Both);
        }
    }

    fn line(&mut self, data: &str) -> io::Result<()> {
        if self.ended {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        let mut bytes = Vec::with_capacity(data.len() + 128);
        if !self.streaming {
            self.streaming = true;
            bytes.extend_from_slice(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            );
        }
        bytes.extend_from_slice(b"data: ");
        bytes.extend_from_slice(data.as_bytes());
        bytes.extend_from_slice(b"\n\n");
        self.stream.write_all(&bytes)
    }
}

/// What a status is called.
fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Internal Server Error",
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn request(text: &str) -> Result<Option<Request>, Refused> {
        Request::read(&mut Cursor::new(text.as_bytes()), &mut Vec::new())
    }

    #[test]
    fn a_request_is_read_with_its_body_whatever_case_its_headers_are_in() {
        let read = request(
            "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost\r\ncontent-LENGTH: 7\r\n\r\n{\"a\":1}and more",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (read.method.as_str(), read.path.as_str()),
            ("POST", "/v1/chat/completions")
        );
        assert_eq!(read.body, b"{\"a\":1}");
        assert!(!read.from_page);
    }

    #[test]
    fn a_request_a_page_makes_is_told_apart() {
        let read = request("GET /dwim HTTP/1.1\r\nOrigin: https://example.com\r\n\r\n")
            .unwrap()
            .unwrap();
        assert!(read.from_page);
    }

    #[test]
    fn a_request_cut_short_or_too_long_is_refused() {
        assert!(request("").unwrap().is_none());
        let Refused(status, _) =
            request("POST / HTTP/1.1\r\nContent-Length: 9\r\n\r\nshort").unwrap_err();
        assert_eq!(status, 400);
        let long = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "x".repeat(MAX_HEAD));
        let Refused(status, _) = request(&long).unwrap_err();
        assert_eq!(status, 431);
        let Refused(status, _) =
            request("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").unwrap_err();
        assert_eq!(status, 411);
    }

    #[test]
    fn a_client_that_waits_to_send_its_body_is_told_to_go_on() {
        let mut told = Vec::new();
        let text = "POST / HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n{}";
        let read = Request::read(&mut Cursor::new(text.as_bytes()), &mut told)
            .unwrap()
            .unwrap();
        assert_eq!(read.body, b"{}");
        assert!(String::from_utf8(told).unwrap().starts_with("HTTP/1.1 100"));
    }
}
