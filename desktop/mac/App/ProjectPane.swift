import AppKit
import Client
import Code
import Map
import SwiftUI

/// A project that is open: its map, the works in it, and the core that
/// answers for it. It goes on while another project is shown.
@MainActor
final class ProjectPane: NSObject, Identifiable {
    /// The map and the work, of which one is seen.
    let view = NSView()
    let map: MapView
    let works: Works
    let look: ProjectLook
    let folder: URL
    private let agent = AgentLayer()
    private let shared = SharedLayer()
    private let code = CodeCard()
    /// The code in the work, where that on the map is another.
    private let changed = CodeCard()
    private let connection: Connection
    /// Told when the project is on the screen.
    var onShown: ((Project) -> Void)?

    /// Told when what the window says of the project has changed.
    var onTitle: (() -> Void)?
    /// Told why the project cannot be opened.
    var onRefused: ((String) -> Void)?
    /// What is shown of it, in a line.
    private(set) var subtitle = ""
    private var isOpen = true

    init(_ folder: URL, core: Core, appearance: Appearance) {
        self.folder = folder
        look = ProjectLook(folder)
        let connection = Connection(core)
        self.connection = connection
        map = MapView(layers: [
            LinksLayer(), PartsLayer(), ChangesLayer(), shared, agent, AttentionLayer(),
        ])
        let works = Works { connection.send($0) }
        self.works = works
        let map = map
        let page = NSHostingView(
            rootView: WorkView(
                works: works, card: changed, map: map,
                leave: {
                    if works.mapped {
                        map.window?.makeFirstResponder(map)
                        return
                    }
                    if works.shown.reading == nil { map.window?.makeFirstResponder(nil) }
                    works.shown.reading = nil
                }
            )
            .modifier(ThemedPage(appearance: appearance)))
        page.sizingOptions = []
        super.init()
        let bar = NSHostingView(rootView: MapBar(map).modifier(ThemedColors(appearance: appearance)))
        bar.sizingOptions = []
        bar.translatesAutoresizingMaskIntoConstraints = false
        map.addSubview(bar)
        map.header = 42
        map.covered = WritingSurface.minimumHeight + WritingSurface.bottom
        NSLayoutConstraint.activate([
            bar.topAnchor.constraint(equalTo: map.safeAreaLayoutGuide.topAnchor),
            bar.leadingAnchor.constraint(equalTo: map.safeAreaLayoutGuide.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: map.safeAreaLayoutGuide.trailingAnchor),
            bar.heightAnchor.constraint(equalToConstant: map.header),
        ])
        map.onNavigate = { [weak map, weak bar] in
            guard let map else { return }
            bar?.rootView = MapBar(map).modifier(ThemedColors(appearance: appearance))
        }
        page.frame = view.bounds
        page.autoresizingMask = [.width, .height]
        view.addSubview(page)
        turn()
        works.onShow = { [weak self] in self?.showWork() }
        works.onDone = { NSApp.requestUserAttention(.informationalRequest) }
        watch()
        map.onSelect = { [weak self] _ in self?.selectOnMap() }
        map.content = code
        code.onNeed = { connection.send(.code($0)) }
        changed.onNeed = { connection.send(.code($0)) }
        changed.onSelect = { file, lines in
            guard !works.mapped, works.shown.reading == file else { return }
            works.shown.about = lines.map { Self.place($0, of: file) }
        }
        for card in [code, changed] { card.onAsk = { works.write() } }
        code.onSelect = { [weak self] file, lines in
            guard let self, works.mapped else { return }
            guard let lines else { return selectOnMap() }
            works.shown.about = Self.place(lines, of: file)
        }
        appearance.follow(map)
        appearance.follow(changed)
        Task { [weak self] in
            for await message in connection.messages { self?.hear(message) }
            // A project that is closed has hung up itself.
            guard let self, isOpen else { return }
            hear(.failed(to: "core", work: nil, reason: "Dwim lost its core. Open the project again."))
        }
        connection.send(.open(folder, since: Launch.since))
    }

    /// Hangs up. What the agents did is still there the next time.
    func close() {
        isOpen = false
        connection.close()
    }

    /// Puts the project first of those used last, if it is read and on the
    /// screen. One that only came back with the app was not used.
    func noteUse() {
        guard Projects.remembers, view.window != nil, works.next.map != nil else { return }
        NSDocumentController.shared.noteNewRecentDocumentURL(folder)
    }

    /// Reads again what may have changed while the user was elsewhere.
    func look(again: Bool = false) {
        if again { connection.send(.reload) } else { works.reread() }
    }

    /// Marks what is changed in two works, whenever that is something else.
    private func watch() {
        let paths = withObservationTracking {
            Set(works.shared.keys)
        } onChange: { [weak self] in
            Task { @MainActor in self?.watch() }
        }
        shared.mark(paths)
        map.refresh()
    }

    /// Shows the map, or the work, whichever is to be seen.
    private func turn() {
        let mapped = withObservationTracking {
            works.mapped
        } onChange: { [weak self] in
            Task { @MainActor in self?.turn() }
        }
        if !(view.window?.firstResponder is WritingView) {
            if mapped { map.window?.makeFirstResponder(map) } else { works.write() }
        }
        name()
    }

    /// Shows the map of another work: the one it had at once, and the one
    /// it has now when the core has read it.
    private func showWork() {
        if let project = works.shown.map { show(project) }
        name()
        follow()
    }

    /// Says beside the project's name what is not said in the window.
    private func name() {
        let work = works.shown
        if work.phase == .blank {
            subtitle = work.map.map(Self.summary) ?? ""
        } else {
            subtitle = works.mapped ? work.title : ""
        }
        onTitle?()
    }

    private func show(_ project: Project) {
        map.show(project)
        name()
    }

    private func hear(_ message: Message) {
        works.hear(message)
        switch message {
        case .map(let project, let work):
            // One that was asked for before another work was shown is late.
            guard work == works.shown.name else { return }
            show(project)
            noteUse()
            onShown?(project)
            onShown = nil
        case .code(let code):
            self.code.show(code)
            changed.show(code)
        case .agent(let work, .doing), .agent(let work, .over), .agent(let work, .failed):
            if work == works.shown.name { follow() }
        case .failed("open", _, let reason):
            onRefused?(reason)
        default:
            break
        }
    }

    /// Has the agent where that of the shown work is.
    private func follow() {
        agent.put(works.shown.place, before: works.shown.places)
        map.refresh()
    }

    private func selectOnMap() {
        guard works.mapped else { return }
        let id = map.id(of: map.selected)
        works.shown.about = id == "" ? nil : id
    }

    private static func place(_ lines: ClosedRange<Int>, of file: String) -> String {
        lines.count == 1
            ? "\(file):\(lines.lowerBound)" : "\(file):\(lines.lowerBound)-\(lines.upperBound)"
    }

    private static func summary(_ project: Project) -> String {
        let (files, change) = project.change
        if project.tracked == false { return "Not in git" }
        let missing = project.missing > 0 ? " · \(project.missing) files missing from disk" : ""
        if files == 0 { return "No changes" + missing }
        let count = files == 1 ? "1 file changed" : "\(files) files changed"
        return "\(count)  +\(change.added) −\(change.removed)" + missing
    }

    /// Whether there are changes to go between, in the file that is shown
    /// or the first of those that changed.
    var isReading: Bool { works.mapped ? !code.isHidden : works.shown.changed.files > 0 }
    func goToChange(forward: Bool) {
        if !works.mapped, works.shown.reading == nil {
            works.shown.reading = works.shown.files.first?.path
            return
        }
        (works.mapped ? code : changed).goToChange(forward: forward)
    }
}

/// What the app was started with.
enum Launch {
    /// The commit that changes are shown since.
    static var since: String {
        ProcessInfo.processInfo.environment["DWIM_SINCE"] ?? "HEAD"
    }
}
