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
    /// The part, file or lines selected, which what is asked is about.
    var about: String?
    /// Whether the map is shown, and not the work.
    var mapped = false
    /// Goes up when the user wants to write.
    private(set) var calls = 0

    /// Told when another work is shown.
    @ObservationIgnored var onShow: (() -> Void)?
    /// Told when the agent of a work is done.
    @ObservationIgnored var onDone: (() -> Void)?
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
    var isWorking: Bool { all.contains { $0.phase == .working } }
    var isDone: Bool { all.contains { !$0.seen } }

    /// The files that changed in the shown work and in another one, with
    /// what the others are called.
    var shared: [String: [String]] {
        var shared: [String: [String]] = [:]
        for work in all where work !== shown {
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

    /// Shows `work`, or the project.
    func show(_ work: Work?) {
        let work = work ?? next
        work.seen = true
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
        mapped = false
        show(nil)
        write()
    }

    /// Start a whole-project request without attaching an earlier map
    /// selection or consuming a draft left in this project.
    func start(_ text: String) {
        let draft = next.draft
        new()
        about = nil
        next.draft = text
        ask()
        next.draft = draft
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
        send(.ask(shown.text, about: about, of: shown.name))
        shown.begin()
        (mapped, about) = (false, nil)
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
        guard shown.phase == .working, let name = shown.name else { return }
        shown.stopping()
        send(.stop(name))
    }

    func keep() {
        guard shown.phase == .waiting, let name = shown.name else { return }
        shown.settle()
        send(.keep(name))
    }

    func discard(_ work: Work) {
        guard work.phase == .waiting, let name = work.name else { return }
        send(.discard(name))
    }

    // MARK: Told by the core

    func hear(_ message: Message) {
        switch message {
        case .work(let note):
            if let work = named(note.id) {
                work.take(note)
            } else if !unnamed.isEmpty {
                unnamed.removeFirst().take(note)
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
            guard work.phase == .waiting, !work.seen else { return }
            if work === shown { work.seen = true }
            onDone?()
        case .step(let name, let at, let step):
            named(name)?.take(step, at: at)
        case .prose(let name, let blocks):
            named(name)?.take(blocks)
        case .result(let name, let result):
            named(name)?.take(result)
        case .closed(let name, _):
            remove(named(name))
        case .refused(let name, let files):
            named(name)?.refuse(files)
        case .failed("copy", let name, let reason):
            // Without a copy there is nothing to keep, only to ask again.
            guard let work = name.flatMap(named) else { return }
            work.fail(reason)
            work.name = nil
            all.removeAll { $0 === work }
            next = work
            if work !== shown { show(work) }
        case .failed(_, let name, let reason):
            (name.flatMap(named) ?? shown).trouble(reason)
        case .themes, .code:
            break
        }
    }

    private func named(_ name: String) -> Work? { all.first { $0.name == name } }

    private func remove(_ work: Work?) {
        guard let work else { return }
        all.removeAll { $0 === work }
        // The core goes back to the project by itself.
        if work === shown {
            shown = next
            onShow?()
        }
    }
}
