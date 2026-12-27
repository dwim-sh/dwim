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

    /// Show the project in `folder`, with what changed since a commit.
    public static func open(_ folder: URL, since: String) -> Request {
        Request(type: "open", dir: folder.path(percentEncoded: false), since: since)
    }
    /// Ask the agent for something, about a part or file if one is given.
    public static func ask(_ text: String, about: String?) -> Request {
        Request(type: "ask", text: text, about: about)
    }
    /// Show what is in the file at `path`.
    public static func code(_ path: String) -> Request { Request(type: "code", path: path) }
    /// Read the project's files again.
    public static let reload = Request(type: "reload")
    /// Get ready for something to be asked.
    public static let prepare = Request(type: "prepare")
    public static let stop = Request(type: "stop")
    public static let keep = Request(type: "keep")
    public static let discard = Request(type: "discard")
}

/// What the core says.
public enum Message: Sendable {
    case map(Project)
    case code(Code)
    case themes([Theme])
    /// There is work that is neither kept nor discarded, and what was asked.
    case work(asked: String)
    case agent(AgentEvent)
    /// The work is over: in how many files, if it was kept.
    case closed(kept: Int?)
    /// The work was not kept: these files changed in the project as well.
    case refused([String])
    case failed(to: String, reason: String)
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
        guard let fields = try? decoder.decode(Fields.self, from: line) else { return nil }
        switch fields.type {
        case "map":
            guard let project = try? decoder.decode(Project.self, from: line) else { return nil }
            self = .map(project)
        case "code":
            guard let code = try? decoder.decode(Code.self, from: line) else { return nil }
            self = .code(code)
        case "themes":
            self = .themes((fields.themes ?? []).map(\.theme))
        case "work":
            self = .work(asked: fields.asked ?? "")
        case "agent":
            guard let event = fields.event?.event else { return nil }
            self = .agent(event)
        case "closed":
            self = .closed(kept: fields.kept)
        case "refused":
            self = .refused(fields.files ?? [])
        case "failed":
            self = .failed(to: fields.to ?? "", reason: fields.reason ?? "")
        default:
            return nil
        }
    }

    /// The fields of every message but a map's.
    private struct Fields: Decodable {
        let type: String
        let asked: String?
        let event: Event?
        let kept: Int?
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
