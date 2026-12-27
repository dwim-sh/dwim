import Client
import Foundation
import Observation

/// What the agent was asked in a project, what it does, and what came of
/// it, as the window shows it.
@MainActor @Observable
final class Work {
    enum Phase {
        /// Nothing is under way.
        case none
        case working
        /// The agent is done, or was stopped, and the user is to say what
        /// becomes of what it did.
        case waiting
    }

    private(set) var phase = Phase.none
    private(set) var asked = ""
    /// What the agent does now, in a few words, and since when it is at it.
    private(set) var now = ""
    private(set) var since = Date.now
    /// The last line that the command it runs has printed.
    private(set) var printed = ""
    /// What it said last.
    private(set) var said = ""
    private(set) var stopped = false
    /// What went wrong, if something did.
    private(set) var problem: String?
    /// How much changed, in files on the map and off it.
    private(set) var changed = (files: 0, change: Change(added: 0, removed: 0))
    private(set) var elsewhere: [Elsewhere] = []

    /// What the user is writing.
    var draft = ""
    /// The part or file selected on the map, which what is asked is about.
    var about: String?
    /// Goes up when the user wants to write.
    private(set) var calls = 0

    @ObservationIgnored private var lastSaid = false
    @ObservationIgnored private let send: (Request) -> Void
    @ObservationIgnored private var prepared = false

    init(send: @escaping (Request) -> Void) {
        self.send = send
    }

    var canAsk: Bool {
        phase != .working && !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    // MARK: Asked by the user

    func write() { calls += 1 }

    /// The user has begun to write, so a copy is made ready.
    func prepare() {
        guard phase == .none, !prepared, !draft.isEmpty else { return }
        prepared = true
        send(.prepare)
    }

    func ask() {
        guard canAsk else { return }
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        begin(text)
        draft = ""
        send(.ask(text, about: about))
    }

    func stop() {
        guard phase == .working else { return }
        turn(to: "Stopping")
        send(.stop)
    }

    func keep() {
        guard phase == .waiting else { return }
        problem = nil
        send(.keep)
    }

    func discard() {
        guard phase == .waiting else { return }
        send(.discard)
    }

    // MARK: Told by the core

    func hear(_ message: Message) {
        switch message {
        case .work(let asked):
            // Of a work that was left: what is asked here is under way.
            guard phase == .none else { return }
            self.asked = asked
            phase = .waiting
        case .map(let project):
            changed = project.change
            elsewhere = project.elsewhere
        case .agent(let event):
            hear(event)
        case .closed:
            phase = .none
            (asked, said, problem, prepared, stopped) = ("", "", nil, false, false)
        case .refused(let files):
            problem =
                "Not kept: you changed the same lines in \(files.formatted(.list(type: .and))). "
                + "Nothing in your project was touched."
        case .failed("ask", let reason):
            // Without a copy there is nothing to keep, only to ask again.
            if phase == .working { draft = asked }
            phase = .none
            prepared = false
            problem = reason
        case .failed(_, let reason):
            problem = reason
        case .themes:
            break
        }
    }

    private func hear(_ event: AgentEvent) {
        if case .said(let text) = event {
            // What it says before a step is not part of what it says after.
            if !lastSaid { said = "" }
            said += text
            lastSaid = true
            turn(to: "Writing")
            return
        }
        lastSaid = false
        switch event {
        case .loading(let text): turn(to: text)
        case .ready, .did, .thought: turn(to: "Thinking")
        case .doing(let step): turn(to: Self.words(for: step))
        case .printing(let line): printed = line
        case .over(let stopped):
            self.stopped = stopped
            phase = .waiting
        case .failed(let reason):
            problem = reason.prefix(1).uppercased() + reason.dropFirst()
            phase = .waiting
            // To send again, once what was wrong is not.
            if draft.isEmpty { draft = asked }
        case .said: break
        }
    }

    private func begin(_ text: String) {
        asked = text
        phase = .working
        (said, problem, stopped, lastSaid) = ("", nil, false, false)
        turn(to: "Getting ready")
    }

    private func turn(to words: String) {
        guard now != words else { return }
        now = words
        since = .now
        printed = ""
    }

    static func words(for step: Step) -> String {
        let what = step.what.split(separator: "\n").first.map(String.init) ?? ""
        return switch step.kind {
        case .read: "Reading \(step.file ?? what)"
        case .search: "Searching for \(what)"
        case .run: "Running \(what)"
        case .write: "Changing \(step.file ?? what)"
        case .other: what
        }
    }
}
