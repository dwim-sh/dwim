import Client
import Foundation
import Observation

/// Something the agent was asked in a project, what it does, and what came
/// of it, as the window shows it.
@MainActor @Observable
final class Work: Identifiable {
    enum Phase {
        /// Nothing was asked yet.
        case none
        case working
        /// The agent is done, or was stopped, and the user is to say what
        /// becomes of what it did.
        case waiting
    }

    /// What the core calls it, once it has said so.
    var name: String?
    /// What it is called on screen.
    var title = ""
    private(set) var phase = Phase.none
    private(set) var asked = ""
    /// What the agent does now, in a few words.
    private(set) var now = ""
    /// The steps it has taken since it was asked. The last one goes on.
    private(set) var steps: [Taken] = []
    /// A sentence of what it thinks, which stays long enough to be read.
    private(set) var thought = ""
    /// The last line that the command it runs has printed.
    private(set) var printed = ""
    /// What it said last, as it wrote it, and to be shown.
    private(set) var said = ""
    private(set) var blocks: [Block] = []
    /// What it says, without the command to show that may end it.
    var saying: String {
        said.components(separatedBy: "```show")[0]
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
    /// What the command it is about prints, if it is about one.
    private(set) var result: Result?
    /// What the user has made of that, until the agent is asked for it.
    var edited: String?
    /// Whether the user edits what is printed though not all has come true.
    var again = false
    private(set) var stopped = false
    /// What went wrong, if something did.
    private(set) var problem: String?
    /// What changed, by the paths of the files.
    private(set) var changes: [String: Change] = [:]
    /// Goes up when what is in the files may have changed.
    private(set) var revision = 0
    /// The changed file the user chose to look at.
    var chosen: String?
    /// Whether the user has seen it since the agent was done.
    var seen = true

    /// What the user is writing.
    var draft = ""

    /// The map of it that was shown last.
    @ObservationIgnored private(set) var map: Project?
    private(set) var overview: ProjectOverview?
    /// The file or folder the agent is at, and those it was at.
    @ObservationIgnored private(set) var place: String?
    @ObservationIgnored private(set) var places: [String] = []
    /// Whether the last thing it did was to say something.
    private(set) var lastSaid = false
    /// Whether it did something since it last said what.
    @ObservationIgnored private var acted = false
    @ObservationIgnored private var thinking = ""
    @ObservationIgnored private var turned = Date.distantPast
    /// The file it changed last.
    private var written: String?

    var changed: (files: Int, change: Change) {
        (changes.count, changes.values.reduce(Change(added: 0, removed: 0), +))
    }

    /// The changed file to show: the one the user chose, or the agent
    /// changed last, or where most is changed.
    var file: String? {
        for path in [chosen, written] {
            if let path, changes[path] != nil { return path }
        }
        return changes.max { ($0.value.added, $1.key) < ($1.value.added, $0.key) }?.key
    }

    var canAsk: Bool {
        phase != .working && !text.isEmpty
    }

    var text: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }

    /// The agent is asked for what was written.
    func begin() {
        asked = text
        if title.isEmpty { title = asked }
        draft = ""
        phase = .working
        seen = true
        (said, problem, stopped, lastSaid) = ("", nil, false, false)
        acted = false
        (steps, thought, thinking, chosen, written) = ([], "", "", nil, nil)
        (blocks, again) = ([], false)
        turn(to: "Getting ready")
    }

    /// Whether what is printed can be edited.
    var canEdit: Bool {
        guard let result, phase != .working, !result.running else { return false }
        return again || result.off == 0
    }

    /// Whether the user has changed what is printed.
    var isEdited: Bool { edited != nil && edited != result?.printed }

    /// The agent is asked for what the user made of the result.
    func want() {
        begin()
        asked = ""
        edited = nil
    }

    func stopping() { turn(to: "Stopping") }

    /// What went wrong is not to be told any longer.
    func settle() { problem = nil }

    /// Nothing came of it: what was asked can be asked again.
    func fail(_ reason: String) {
        if draft.isEmpty { draft = asked }
        phase = .none
        title = ""
        problem = reason
    }

    // MARK: Told by the core

    func take(_ note: WorkNote) {
        name = note.id
        title = note.name
        guard phase == .none else { return }
        asked = note.asked
        said = note.said
        phase = note.working ? .working : .waiting
    }

    func take(_ map: Project) {
        self.map = map
        if phase == .none { overview = ProjectOverview(map) }
        // The files that differ in the project itself are not a work's.
        changes = map.parts.flatMap(\.files).reduce(into: [:]) { $0[$1.id] = $1.change }
        revision += 1
    }

    func take(_ changes: [String: Change]) {
        self.changes = changes
        revision += 1
    }

    func take(_ blocks: [Block]) { self.blocks = blocks }

    func take(_ result: Result) {
        // What the user has written is about what was printed then.
        if result.printed != self.result?.printed, !isEdited { edited = nil }
        self.result = result
        if result.wanted, phase == .waiting, result.off == 0 { again = false }
    }

    func take(_ step: Taken, at: Int) {
        if at < steps.count { steps[at] = step } else { steps.append(step) }
    }

    func refuse(_ files: [String]) {
        problem =
            "Not kept: you changed the same lines in \(files.formatted(.list(type: .and))). "
            + "Nothing in your project was touched."
    }

    func trouble(_ reason: String) {
        problem = reason
        if phase == .working { phase = .waiting }
    }

    func hear(_ event: AgentEvent) {
        if case .said(let text) = event {
            // What it says before a step is not part of what it says after.
            if acted { (said, acted) = ("", false) }
            // After more thought it goes on, in another paragraph.
            if !lastSaid, !said.isEmpty { said += "\n\n" }
            said += text
            lastSaid = true
            turn(to: "Writing")
            return
        }
        lastSaid = false
        switch event {
        case .loading(let text): turn(to: text)
        case .ready, .did: turn(to: "Thinking")
        case .thought(let text):
            turn(to: "Thinking")
            think(text)
        case .doing(let step):
            acted = true
            turn(to: Self.words(for: step))
            go(to: step.file)
            if step.kind == .write { written = step.file }
        case .printing(let line): printed = line
        case .over(let stopped):
            self.stopped = stopped
            phase = .waiting
            seen = false
            go(to: nil)
        case .failed(let reason):
            problem = reason.prefix(1).uppercased() + reason.dropFirst()
            phase = .waiting
            seen = false
            go(to: nil)
            // To send again, once what was wrong is not.
            if draft.isEmpty { draft = asked }
        case .said: break
        }
    }

    private func go(to path: String?) {
        if let place, place != path, !places.contains(place) { places.append(place) }
        place = path
    }

    private func turn(to words: String) {
        guard now != words else { return }
        now = words
        (printed, thought, thinking) = ("", "", "")
    }

    /// Shows the last whole sentence of what it thinks, and the next one
    /// only when there was time to read it.
    private func think(_ text: String) {
        thinking = String((thinking + text).suffix(600))
        guard turned.timeIntervalSinceNow < -3 else { return }
        let ends = thinking.indices.filter { at in
            let after = thinking.index(after: at)
            return thinking[at].isNewline
                || (".?!".contains(thinking[at]) && after < thinking.endIndex
                    && thinking[after].isWhitespace)
        }
        guard ends.count > 1 else { return }
        let sentence = thinking[thinking.index(after: ends[ends.count - 2])...ends[ends.count - 1]]
            .trimmingCharacters(in: .whitespacesAndNewlines)
        // Neither a piece of code nor the number of a list.
        guard sentence.count > 40, sentence.last == "." else { return }
        thought = sentence
        turned = .now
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
