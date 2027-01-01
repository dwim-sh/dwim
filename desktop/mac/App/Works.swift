import Client
import Foundation
import Observation

/// The works in a project, the one that is shown, and what the user does
/// with it.
@MainActor @Observable
final class Works {
    /// The newest first.
    private(set) var all: [Work] = []
    /// The work that is shown: with nothing asked in it yet, that is the
    /// project itself.
    private(set) var shown: Work
    /// The one to come, which has what the user writes for it.
    private(set) var next: Work
    /// Whether the map is shown, and not the work.
    var mapped = false
    /// Goes up when the user wants to write.
    private(set) var calls = 0

    /// Told when another work is shown.
    @ObservationIgnored var onShow: (() -> Void)?
    /// Told when the agent of a work is done.
    @ObservationIgnored var onDone: (() -> Void)?
    /// Whether there is no model to ask yet.
    var needsSetup: () -> Bool = { false }
    /// Asked for already, and not yet given a name by the core.
    @ObservationIgnored private var unnamed: [Work] = []
    @ObservationIgnored private var prepared = false
    @ObservationIgnored private let send: (Request) -> Void

    init(send: @escaping (Request) -> Void) {
        self.send = send
        let next = Work()
        (self.next, shown) = (next, next)
    }

    /// Whether the agent is at any of them, and whether any is done and was
    /// not looked at since.
    var isWorking: Bool { all.contains { $0.phase.isWorking } }
    var isDone: Bool { all.contains { !$0.seen } }

    /// The files that changed in the shown work and in another one, with
    /// what the others are called. What has landed is the project's.
    var shared: [String: [String]] {
        var shared: [String: [String]] = [:]
        guard !shown.landed else { return shared }
        for work in all where work !== shown && !work.landed {
            for path in work.changes.keys where shown.changes[path] != nil && shown !== next {
                shared[path, default: []].append(work.title)
            }
        }
        return shared
    }

    // MARK: Asked by the user

    /// Has the map of what is shown read again.
    func reread() {
        if shown === next || shown.name != nil { send(.show(shown.name)) }
    }

    func write() { calls += 1 }

    /// Has what the user writes be about `text`, which is put before it.
    func quote(_ text: String) {
        let lines = text.trimmingCharacters(in: .whitespacesAndNewlines)
            .components(separatedBy: .newlines)
        guard lines != [""] else { return }
        let quoted = lines.count == 1 ? "“\(lines[0])” " : lines.map { "> " + $0 + "\n" }.joined()
        let before = shown.draft
        let isOpen = before.isEmpty || before.last?.isWhitespace == true
        shown.draft = before + (isOpen ? "" : lines.count == 1 ? " " : "\n") + quoted
        write()
    }

    /// Shows `work`, or the project.
    func show(_ work: Work?) {
        let work = work ?? next
        work.seen = true
        mapped = false
        guard work !== shown else { return }
        shown = work
        if work === next || work.name != nil { send(.show(work.name)) }
        onShow?()
    }

    /// Shows the one after the shown one, or before it.
    func step(_ by: Int) {
        let list = [next] + all
        guard let at = list.firstIndex(where: { $0 === shown }) else { return }
        show(list[(at + by + list.count) % list.count])
    }

    /// Goes to where something new is asked for.
    func new() {
        show(nil)
        write()
    }

    /// Start a whole-project request without attaching an earlier map
    /// selection or consuming a draft left in this project.
    func start(_ text: String) {
        let draft = (next.draft, next.about)
        new()
        next.about = nil
        next.draft = text
        ask()
        (next.draft, next.about) = draft
    }

    /// Asks for `text`, or has it ready to send where nothing is written
    /// while there is no model to ask. Says whether it was asked.
    func suggest(_ text: String) -> Bool {
        guard needsSetup() else {
            start(text)
            return true
        }
        if shown.text.isEmpty { shown.draft = text }
        write()
        return false
    }

    /// Runs the program that is shown once more.
    func runAgain() {
        guard let name = shown.name else { return }
        send(.again(name))
    }

    /// Has the agent make the program print what the user wrote.
    func want() {
        guard shown.isEdited, shown.canEdit, let name = shown.name, let text = shown.edited
        else { return }
        send(.want(text, of: name))
        shown.want()
    }

    /// The user has begun to write, so a copy is made ready.
    func prepare() {
        guard shown === next, !prepared, !next.draft.isEmpty else { return }
        prepared = true
        send(.prepare)
    }

    func ask() {
        guard shown.canAsk else { return }
        send(.ask(shown.text, about: shown.about, of: shown.name))
        shown.begin()
        mapped = false
        if shown === next { place() }
    }

    /// What was to come is there now, and another is to come.
    private func place() {
        all.insert(shown, at: 0)
        unnamed.append(shown)
        next = Work()
        prepared = false
    }

    func rename(_ work: Work, _ title: String) {
        guard let name = work.name else { return }
        let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty else { return }
        work.title = title
        send(.rename(name, title))
    }

    func stop() {
        // One without a name yet is stopped once it has one.
        if shown.stop(), let name = shown.name { send(.stop(name)) }
    }

    func delete(_ work: Work) {
        guard let name = work.name, work.delete() else { return }
        send(.delete(name))
    }

    // MARK: Told by the core

    func hear(_ message: Message) {
        switch message {
        case .work(let note):
            if let work = named(note.id) {
                work.take(note)
            } else if !unnamed.isEmpty {
                let work = unnamed.removeFirst()
                work.take(note)
                if work.phase == .stopping { send(.stop(note.id)) }
            } else {
                let work = Work()
                work.take(note)
                all.insert(work, at: 0)
            }
        case .map(let project, let name):
            (name.map(named) ?? next)?.take(project)
        case .changed(let name, let files):
            named(name)?.take(files)
        case .agent(let name, let event):
            guard let work = named(name) else { return }
            work.hear(event)
            guard work.phase.isWaiting, !work.seen else { return }
            if work === shown { work.seen = true }
            onDone?()
        case .step(let name, let at, let step):
            named(name)?.take(step, at: at)
        case .prose(let name, let blocks):
            named(name)?.take(blocks)
        case .result(let name, let result):
            named(name)?.take(result)
        case .landed(let name):
            named(name)?.land()
        case .closed(let name):
            remove(named(name))
        case .refused(let name, let files):
            named(name)?.refuse(files)
        case .failed("copy", let name, let reason):
            if let work = name.flatMap(named) { takeBack(work, reason) }
        case .failed("ask", nil, let reason) where !unnamed.isEmpty:
            takeBack(unnamed.removeFirst(), reason)
        case .failed("core", _, let reason):
            for work in all where work !== shown { work.trouble(reason, to: "core") }
            shown.trouble(reason, to: "core")
        case .failed(let to, let name, let reason):
            (name.flatMap(named) ?? shown).trouble(reason, to: to)
        case .themes, .code:
            break
        }
    }

    /// A work that could not start is the one to come again. What was
    /// written for that one is still to be sent.
    private func takeBack(_ work: Work, _ reason: String) {
        let wasWriting = shown === next
        work.fail(reason)
        if !next.text.isEmpty { work.draft += "\n\n" + next.draft }
        all.removeAll { $0 === work }
        next = work
        // A late failure must not pull the user out of a different request.
        if wasWriting { show(work) }
    }

    private func named(_ name: String) -> Work? { all.first { $0.name == name } }

    private func remove(_ work: Work?) {
        guard let work else { return }
        all.removeAll { $0 === work }
        // The core goes back to the project by itself.
        if work === shown {
            mapped = false
            shown = next
            onShow?()
        }
    }
}
