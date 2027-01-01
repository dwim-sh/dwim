import Client
import Foundation
import Observation

/// Something the agent was asked in a project, what it does, and what came
/// of it, as the window shows it.
@MainActor @Observable
final class Work: Identifiable {
    /// What the core calls it, once it has said so.
    var name: String?
    /// What it is called on screen.
    var title = ""
    private(set) var phase = Phase.blank
    private(set) var asked = ""
    /// What the agent does now, in a few words.
    var now: String { phase == .stopping ? "Stopping" : doing }
    private var doing = ""
    /// The steps it has taken since it was asked. The last one goes on.
    private(set) var steps: [Taken] = []
    /// The steps the agent said, as they are to be shown, by their place.
    private(set) var prose: [Int: [Block]] = [:]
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
    /// What went wrong, if something did.
    private(set) var problem: String?
    /// Whether the project has what was done.
    private(set) var landed = false
    /// What changed, by the paths of the files.
    private(set) var changes: [String: Change] = [:]
    /// Goes up when what is in the files may have changed.
    private(set) var revision = 0
    private var opened: String?
    /// Whether the user has seen it since the agent was done.
    var seen = true

    /// What the user is writing.
    var draft = ""
    /// The part, file or lines attached to this draft.
    var about: String?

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

    var changed: (files: Int, change: Change) {
        (changes.count, changes.values.reduce(Change(added: 0, removed: 0), +))
    }

    /// The changed files, the one where most is changed first.
    var files: [(path: String, change: Change)] {
        changes.sorted {
            let (one, other) = ($0.value.added + $0.value.removed, $1.value.added + $1.value.removed)
            return one == other ? $0.key < $1.key : one > other
        }.map { ($0.key, $0.value) }
    }

    /// The changed file that is read, in place of the page, if one is.
    var reading: String? {
        get { opened.flatMap { changes[$0] == nil ? nil : $0 } }
        set { opened = newValue }
    }

    /// What goes on right now: what it prints or thinks, if it does.
    var meanwhile: String {
        if phase == .stopping { return now }
        return [printed, thought].first { !$0.isEmpty } ?? now
    }

    var canAsk: Bool { phase.after(.ask) != nil && !text.isEmpty }
    var canStop: Bool { phase.after(.stop) != nil }
    var canDelete: Bool { phase.after(.delete) != nil }

    var text: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }

    /// Goes to the phase that `event` leads to. Says whether there is one.
    @discardableResult
    private func move(_ event: Phase.Event) -> Bool {
        guard let next = phase.after(event) else { return false }
        phase = next
        return true
    }

    /// The agent is asked for what was written.
    func begin() {
        begin(prompt: text)
    }

    /// Only sending the prompt consumes it. An edit to program output is
    /// a separate request and leaves the next prompt ready to finish.
    private func begin(prompt: String?) {
        guard move(.ask) else { return }
        asked = prompt ?? ""
        if let prompt {
            if title.isEmpty { title = prompt }
            draft = ""
            about = nil
        }
        seen = true
        (said, problem, lastSaid, landed) = ("", nil, false, false)
        acted = false
        (steps, thought, thinking, opened) = ([], "", "", nil)
        (blocks, prose, again) = ([], [:], false)
        turn(to: "Getting ready")
    }

    /// Whether what is printed can be edited.
    var canEdit: Bool {
        guard let result, phase.isWaiting, !result.running else { return false }
        return again || result.off == 0
    }

    /// Whether the user has changed what is printed.
    var isEdited: Bool { edited != nil && edited != result?.printed }

    /// The agent is asked for what the user made of the result.
    func want() {
        begin(prompt: nil)
        edited = nil
    }

    /// The agent is told to stop. Says whether it was at it.
    func stop() -> Bool { move(.stop) }

    /// It is to be deleted. Says whether it can be.
    func delete() -> Bool { move(.delete) }

    /// The project has what was done.
    func land() { landed = true }

    /// Nothing came of it: what was asked can be asked again.
    func fail(_ reason: String) {
        guard move(.unstarted) else { return }
        if draft.isEmpty { draft = asked }
        (name, title, problem) = (nil, "", reason)
    }

    // MARK: Told by the core

    func take(_ note: WorkNote) {
        name = note.id
        title = note.name
        // One that was left from before is as the core says.
        guard move(.ask) else { return }
        asked = note.asked
        said = note.said
        landed = note.landed
        if !note.working { move(.end(stopped: false)) }
    }

    func take(_ map: Project) {
        self.map = map
        if phase == .blank { overview = ProjectOverview(map) }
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
        if result.wanted, phase.isWaiting, result.off == 0 { again = false }
    }

    func take(_ step: Taken, at: Int) {
        if at < steps.count { steps[at] = step } else { steps.append(step) }
        // What it said last is this step, now that it acts on it.
        let start = saying.prefix { !$0.isNewline }
        if prose[at] == nil, !start.isEmpty, step.text.hasPrefix(start) {
            prose[at] = blocks
        }
    }

    func refuse(_ files: [String]) {
        problem =
            "Not in your project: you changed the same lines in "
            + "\(files.formatted(.list(type: .and))). Nothing was overwritten."
    }

    /// The core could not do what it was asked `to`. Only what the phase
    /// is about changes that: a work goes on if it cannot be renamed.
    func trouble(_ reason: String, to: String) {
        problem = reason
        switch to {
        case "ask", "want", "stop": move(.end(stopped: false))
        case "delete": move(.restore)
        // Nobody is there any more to go on with it.
        case "core": if !move(.end(stopped: true)) { move(.restore) }
        default: break
        }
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
        case .printing(let line): printed = line
        case .over(let stopped):
            move(.end(stopped: stopped))
            seen = false
            go(to: nil)
        case .failed(let reason):
            problem = reason.prefix(1).uppercased() + reason.dropFirst()
            move(.end(stopped: false))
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
        guard doing != words else { return }
        doing = words
        (printed, thought, thinking) = ("", "", "")
    }

    /// Shows the last whole sentence of what it thinks, and the next one
    /// only when there was time to read it.
    private func think(_ text: String) {
        thinking = String((thinking + text).suffix(600))
        guard turned.timeIntervalSinceNow < -6 else { return }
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
