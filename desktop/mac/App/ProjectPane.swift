import AppKit
import Client
import Code
import Map
import SwiftUI

/// A project that is open: its map, the works in it, and the core that
/// answers for it. It goes on while another project is shown.
@MainActor
final class ProjectPane: NSObject, Identifiable {
    let map: MapView
    let works: Works
    let look: ProjectLook
    let folder: URL
    private let agent = AgentLayer()
    private let shared = SharedLayer()
    private let code = CodeCard()
    private let connection: Connection
    private let panel: NSHostingView<WorkPanel>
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
        panel = NSHostingView(
            rootView: WorkPanel(
                works: works,
                discard: { NSApp.sendAction(#selector(MainWindow.discardWork(_:)), to: nil, from: nil) },
                leave: { map.window?.makeFirstResponder(map) }))
        super.init()
        lay(panel)
        makeRoom()
        works.onShow = { [weak self] in self?.showWork() }
        works.onDone = { NSApp.requestUserAttention(.informationalRequest) }
        watch()
        map.onSelect = { [weak self] _ in self?.select() }
        map.content = code
        code.onNeed = { connection.send(.code($0)) }
        code.onOpen = { [weak self] in self?.works.reading = $0 }
        code.onSelect = { [weak self] file, lines in self?.select(lines, of: file) }
        appearance.follow(map)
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

    /// Leaves the panel the room it needs, which is more once something was
    /// asked, and moves the map out of it if all of the map is shown.
    private func makeRoom() {
        let room = withObservationTracking {
            works.shown.phase == .none ? WorkPanel.height : WorkPanel.told
        } onChange: { [weak self] in
            Task { @MainActor in self?.makeRoom() }
        }
        guard room != map.covered else { return }
        map.covered = room
        if map.fitted { map.showAll(nil) }
    }

    /// Shows the map of another work: the one it had at once, and the one
    /// it has now when the core has read it.
    private func showWork() {
        if let project = works.shown.map { show(project) }
        if works.shown.phase != .none {
            subtitle = works.shown.title
            onTitle?()
        }
        follow()
        select()
    }

    private func show(_ project: Project) {
        map.show(project)
        let work = works.shown
        subtitle = work.phase == .none ? Self.summary(project) : work.title
        onTitle?()
    }

    /// Puts the panel at the bottom of the map, as tall as it needs to be.
    private func lay(_ panel: NSView) {
        map.addSubview(panel)
        panel.postsFrameChangedNotifications = true
        NotificationCenter.default.addObserver(
            self, selector: #selector(panelResized), name: NSView.frameDidChangeNotification,
            object: panel)
        panel.isHidden = true
        panel.translatesAutoresizingMaskIntoConstraints = false
        let wide = panel.widthAnchor.constraint(
            equalTo: map.safeAreaLayoutGuide.widthAnchor)
        // Its width is not that of the text in it.
        panel.setContentHuggingPriority(NSLayoutConstraint.Priority(1), for: .horizontal)
        // Less than what holds the window and the sidebar at their sizes.
        wide.priority = NSLayoutConstraint.Priority(200)
        NSLayoutConstraint.activate([
            wide,
            panel.widthAnchor.constraint(
                lessThanOrEqualTo: map.safeAreaLayoutGuide.widthAnchor),
            panel.widthAnchor.constraint(lessThanOrEqualToConstant: WorkPanel.width + 32),
            panel.centerXAnchor.constraint(equalTo: map.safeAreaLayoutGuide.centerXAnchor),
            panel.bottomAnchor.constraint(equalTo: map.bottomAnchor),
            panel.topAnchor.constraint(
                greaterThanOrEqualTo: map.safeAreaLayoutGuide.topAnchor, constant: 8),
        ])
    }

    @objc private func panelResized() { map.contentCovered = panel.frame.height }

    private func hear(_ message: Message) {
        works.hear(message)
        switch message {
        case .map(let project, let work):
            // One that was asked for before another work was shown is late.
            guard work == works.shown.name else { return }
            show(project)
            panel.isHidden = false
            if Projects.remembers {
                NSDocumentController.shared.noteNewRecentDocumentURL(folder)
            }
            onShown?(project)
            onShown = nil
        case .code(let code):
            self.code.show(code)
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

    private func select() {
        let id = map.id(of: map.selected)
        works.about = id == "" ? nil : id
    }

    /// What is asked next is about the lines that are selected, if any are,
    /// and else about what is selected on the map.
    private func select(_ lines: ClosedRange<Int>?, of file: String) {
        guard let lines else { return select() }
        works.about =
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

    /// Whether what is in a file is shown, and going between its changes.
    var isReading: Bool { !code.isHidden }
    func goToChange(forward: Bool) { code.goToChange(forward: forward) }
}

/// What the app was started with.
enum Launch {
    /// The commit that changes are shown since.
    static var since: String {
        ProcessInfo.processInfo.environment["DWIM_SINCE"] ?? "HEAD"
    }
}
