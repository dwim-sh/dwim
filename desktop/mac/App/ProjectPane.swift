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
    private let panel: NSHostingView<AnyView>
    private let work: NSHostingView<WorkView>
    /// Told when the project is on the screen.
    var onShown: ((Project) -> Void)?

    /// Told when what the window says of the project has changed.
    var onTitle: (() -> Void)?
    /// Told why the project cannot be opened.
    var onRefused: ((String) -> Void)?
    /// What is shown of it, in a line.
    private(set) var subtitle = ""
    private var isOpen = true
    /// The room at the bottom of the map that is for asking.
    private static let room: CGFloat = 76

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
            rootView: AnyView(
                AskBox(works: works, leave: { map.window?.makeFirstResponder(map) })
                    .modifier(ThemedColors(appearance: appearance))
                    .shadow(color: .black.opacity(0.16), radius: 14, y: 5)
                    .padding(EdgeInsets(top: 0, leading: 16, bottom: 16, trailing: 16))))
        work = NSHostingView(
            rootView: WorkView(
                works: works, card: changed, appearance: appearance,
                commands: Commands(folder),
                discard: { NSApp.sendAction(#selector(MainWindow.discardWork(_:)), to: nil, from: nil) },
                leave: { map.window?.makeFirstResponder(nil) }))
        work.sizingOptions = []
        super.init()
        lay(panel)
        map.covered = Self.room
        for view in [map, work] {
            view.frame = self.view.bounds
            view.autoresizingMask = [.width, .height]
            self.view.addSubview(view)
        }
        turn()
        works.onShow = { [weak self] in self?.showWork() }
        works.onDone = { NSApp.requestUserAttention(.informationalRequest) }
        watch()
        map.onSelect = { [weak self] _ in self?.select() }
        map.content = code
        code.onNeed = { connection.send(.code($0)) }
        changed.onNeed = { connection.send(.code($0)) }
        changed.onSelect = { [weak self] file, lines in
            self?.works.about = lines.map { Self.place($0, of: file) }
        }
        code.onSelect = { [weak self] file, lines in self?.select(lines, of: file) }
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
        work.isHidden = mapped
        map.isHidden = !mapped
        if mapped { map.window?.makeFirstResponder(map) } else { works.write() }
        name()
    }

    /// Shows the map of another work: the one it had at once, and the one
    /// it has now when the core has read it.
    private func showWork() {
        if let project = works.shown.map { show(project) }
        name()
        follow()
        select()
    }

    /// Says beside the project's name what is not said in the window.
    private func name() {
        let work = works.shown
        if work.phase == .none {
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
            panel.widthAnchor.constraint(lessThanOrEqualToConstant: 700 + 32),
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

    private func select() {
        let id = map.id(of: map.selected)
        works.about = id == "" ? nil : id
    }

    /// What is asked next is about the lines that are selected, if any are,
    /// and else about what is selected on the map.
    private func select(_ lines: ClosedRange<Int>?, of file: String) {
        guard let lines else { return select() }
        works.about = Self.place(lines, of: file)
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

    /// Whether what is in a file is shown, and going between its changes.
    var isReading: Bool { works.mapped ? !code.isHidden : works.shown.file != nil }
    func goToChange(forward: Bool) {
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
