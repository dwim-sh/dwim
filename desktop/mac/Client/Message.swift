import AppKit
import Theme

/// What the core is asked for.
public struct Request: Encodable, Sendable {
    let type: String
    var dir: String?
    var path: String?
    var since: String?
    var text: String?
    var about: String?
    /// The work it is about, by the name the core gave it.
    var work: String?
    var name: String?

    /// Show the project in `folder`, with what changed since a commit.
    public static func open(_ folder: URL, since: String) -> Request {
        Request(type: "open", dir: folder.path(percentEncoded: false), since: since)
    }
    /// Show what a work made of the project, or the project itself.
    public static func show(_ work: String?) -> Request { Request(type: "show", work: work) }
    /// Ask the agent of a work for more, or for something new, about a part
    /// or file if one is given.
    public static func ask(_ text: String, about: String?, of work: String?) -> Request {
        Request(type: "ask", text: text, about: about, work: work)
    }
    /// Run the program that is shown for `work` once more.
    public static func again(_ work: String) -> Request {
        Request(type: "again", work: work)
    }
    /// Have the command of a work print `text`.
    public static func want(_ text: String, of work: String) -> Request {
        Request(type: "want", text: text, work: work)
    }
    public static func rename(_ work: String, _ name: String) -> Request {
        Request(type: "rename", work: work, name: name)
    }
    public static func stop(_ work: String) -> Request { Request(type: "stop", work: work) }
    /// Do away with a work. What it did to the project stays.
    public static func delete(_ work: String) -> Request { Request(type: "delete", work: work) }
    /// Show what is in the file at `path`.
    public static func code(_ path: String) -> Request { Request(type: "code", path: path) }
    /// Read the project's files again.
    public static let reload = Request(type: "reload")
    /// Get ready for something to be asked.
    public static let prepare = Request(type: "prepare")
}

/// What the core says.
public enum Message: Sendable {
    /// The project, or what a work made of it.
    case map(Project, work: String?)
    /// What a work that is not shown has changed, by the paths of files.
    case changed(work: String, files: [String: Change])
    case code(Code)
    case themes([Theme])
    /// There is a work in the project.
    case work(WorkNote)
    case agent(work: String, AgentEvent)
    /// A step the agent takes, by its place among those since something was
    /// asked.
    case step(work: String, at: Int, Taken)
    /// What the agent said last, to be shown.
    case prose(work: String, [Block])
    /// What the command of a work prints.
    case result(work: String, Result)
    /// The project has what was done in a work.
    case landed(work: String)
    /// The work is gone.
    case closed(work: String)
    /// What was done is not in the project: the same lines of these files
    /// changed there.
    case refused(work: String, [String])
    case failed(to: String, work: String?, reason: String)
}

/// What the core knows of a work.
public struct WorkNote: Sendable {
    public let id: String
    public let name: String
    /// What was asked last, and what the agent said to it.
    public let asked: String
    public let said: String
    /// Whether the project has what was done.
    public let landed: Bool
    /// Whether the agent is at it.
    public let working: Bool
}

/// What the agent does, as it happens.
public enum AgentEvent: Sendable, Equatable {
    case loading(String)
    case ready(model: String)
    case thought(String)
    case said(String)
    case doing(Step)
    case printing(String)
    case did
    case over(stopped: Bool)
    case failed(String)
}

/// What a command prints, next to what it should.
public struct Result: Decodable, Sendable, Equatable {
    public enum State: String, Decodable, Sendable {
        /// As it was; asked for and printed; asked for and not printed yet;
        /// still printed; printed though nobody asked for it; and not
        /// printed any more though nobody asked for that.
        case same, `true`, wanted, old, new, gone
    }

    public struct Row: Decodable, Sendable, Equatable {
        public let state: State
        public let text: String
    }

    public let command: String
    /// Whether it is being run, and these are the rows from before.
    public let running: Bool
    /// Whether it ended as it should.
    public let ok: Bool
    /// Whether the user has said what it should print.
    public let wanted: Bool
    public let rows: [Row]
    public let problem: String?

    /// What it prints.
    public var printed: String {
        shown.map(\.text).joined(separator: "\n")
    }

    /// The rows that are printed.
    public var shown: [Row] { rows.filter { $0.state != .wanted && $0.state != .gone } }

    /// How many lines are not as they should be.
    public var off: Int { rows.count { $0.state == .wanted || $0.state == .old } }
    /// How many changed that nobody changed.
    public var others: Int {
        max(rows.count { $0.state == .new }, rows.count { $0.state == .gone })
    }
}

/// A step the agent takes: what it is, in a sentence, and how the last
/// command of it ended, if one did.
public struct Taken: Sendable, Equatable {
    public let text: String
    public let ok: Bool?
}

/// Something the agent does with a tool.
public struct Step: Sendable, Equatable {
    public enum Kind: String, Sendable {
        case read, search, run, write, other
    }
    public let kind: Kind
    public let what: String
    /// The file or folder it is in.
    public let file: String?

    public init(kind: Kind, what: String, file: String?) {
        self.kind = kind
        self.what = what
        self.file = file
    }
}

extension Message {
    /// Reads a line from the core: nothing if it is of a kind the app does
    /// not know, which a newer core may send.
    public init?(line: Data) {
        let decoder = JSONDecoder()
        guard let kind = try? decoder.decode(Kind.self, from: line) else { return nil }
        if kind.type == "prose" {
            guard let prose = try? decoder.decode(Prose.self, from: line) else { return nil }
            self = .prose(work: prose.work, prose.blocks)
            return
        }
        if kind.type == "result" {
            guard let result = try? decoder.decode(Result.self, from: line),
                let about = try? decoder.decode(About.self, from: line)
            else { return nil }
            self = .result(work: about.work, result)
            return
        }
        if kind.type == "changed" {
            guard let changes = try? decoder.decode(Changes.self, from: line) else { return nil }
            self = .changed(work: changes.work, files: changes.files)
            return
        }
        guard let fields = try? decoder.decode(Fields.self, from: line) else { return nil }
        switch fields.type {
        case "map":
            guard let project = try? decoder.decode(Project.self, from: line) else { return nil }
            self = .map(project, work: fields.work)
        case "code":
            guard let code = try? decoder.decode(Code.self, from: line) else { return nil }
            self = .code(code)
        case "themes":
            self = .themes((fields.themes ?? []).map(\.theme))
        case "work":
            self = .work(
                WorkNote(
                    id: fields.work ?? "", name: fields.name ?? "", asked: fields.asked ?? "",
                    said: fields.said ?? "", landed: fields.landed ?? false,
                    working: fields.working ?? false))
        case "agent":
            guard let event = fields.event?.event else { return nil }
            self = .agent(work: fields.work ?? "", event)
        case "step":
            self = .step(
                work: fields.work ?? "", at: fields.at ?? 0,
                Taken(text: fields.text ?? "", ok: fields.ok))
        case "landed":
            self = .landed(work: fields.work ?? "")
        case "closed":
            self = .closed(work: fields.work ?? "")
        case "refused":
            self = .refused(work: fields.work ?? "", fields.files ?? [])
        case "failed":
            self = .failed(to: fields.to ?? "", work: fields.work, reason: fields.reason ?? "")
        default:
            return nil
        }
    }

    private struct Kind: Decodable { let type: String }
    private struct About: Decodable { let work: String }
    private struct Prose: Decodable {
        let work: String
        let blocks: [Block]
    }

    /// Its files are not the list that others have.
    private struct Changes: Decodable {
        let work: String
        let files: [String: Change]
    }

    /// The fields of every message but a map's.
    private struct Fields: Decodable {
        let type: String
        let work: String?
        let name: String?
        let asked: String?
        let said: String?
        let working: Bool?
        let event: Event?
        let at: Int?
        let text: String?
        let ok: Bool?
        let landed: Bool?
        let files: [String]?
        let to: String?
        let reason: String?
        let themes: [Colors]?
    }

    private struct Event: Decodable {
        let type: String
        let text: String?
        let model: String?
        let kind: String?
        let what: String?
        let file: String?
        let line: String?
        let stopped: Bool?
        let reason: String?

        var event: AgentEvent? {
            switch type {
            case "loading": .loading(text ?? "")
            case "ready": .ready(model: model ?? "")
            case "thought": .thought(text ?? "")
            case "said": .said(text ?? "")
            case "doing":
                .doing(
                    Step(
                        kind: Step.Kind(rawValue: kind ?? "") ?? .other, what: what ?? "",
                        file: file))
            case "printing": .printing(line ?? "")
            case "did": .did
            case "over": .over(stopped: stopped ?? false)
            case "failed": .failed(reason ?? "")
            default: nil
            }
        }
    }

    private struct Colors: Decodable {
        let name: String
        let dark: Bool
        let colors: [String: String]

        var theme: Theme {
            var known: [Theme.Role: NSColor] = [:]
            for (name, hex) in colors {
                if let role = Theme.Role(rawValue: name) { known[role] = NSColor(hex: hex) }
            }
            return Theme(name: name, dark: dark, colors: known)
        }
    }
}
