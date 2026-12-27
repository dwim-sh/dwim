import AppKit
import Client
import Code
import Map
import SwiftUI

/// The window of a project.
@MainActor
final class ProjectWindow: NSObject, NSToolbarDelegate, NSWindowDelegate, NSMenuItemValidation {
    let map: MapView
    let works: Works
    private let look = ProjectLook()
    private let agent = AgentLayer()
    private let shared = SharedLayer()
    private let code = CodeCard()
    private let connection: Connection
    private let panel: NSHostingView<WorkPanel>
    private let window: NSWindow
    /// The view with the works in it.
    private(set) var list: NSView?
    private var empty: NSView?
    private(set) var folder: URL?
    /// Told when the project is on the screen.
    var onShown: ((Project) -> Void)?

    /// Told when the window is closed, by the user.
    var onClose: (() -> Void)?
    private(set) var isOpen = true

    init(core: Core, appearance: Appearance) {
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
                discard: { NSApp.sendAction(#selector(ProjectWindow.discardWork(_:)), to: nil, from: nil) },
                leave: { map.window?.makeFirstResponder(map) }))
        window = NSWindow(
            contentRect: CGRect(x: 0, y: 0, width: 1180, height: 760),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered, defer: false)
        super.init()
        window.isReleasedWhenClosed = false
        window.minSize = CGSize(width: 560, height: 400)
        window.contentViewController = split()
        window.setContentSize(CGSize(width: 1180, height: 760))
        window.delegate = self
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
        window.tabbingMode = .preferred
        window.tabbingIdentifier = "project"
        window.tab.accessoryView = NSHostingView(rootView: ProjectMark(look: look, works: works))
        let toolbar = NSToolbar(identifier: "project")
        toolbar.delegate = self
        toolbar.displayMode = .iconOnly
        window.toolbar = toolbar
        window.toolbarStyle = .unified
        window.center()
        window.setFrameAutosaveName("project")
        appearance.follow(map)
        Task { [weak self] in
            for await message in connection.messages { self?.hear(message) }
            // A window that is closed has hung up itself.
            guard let self, isOpen else { return }
            hear(.failed(to: "core", work: nil, reason: "Dwim lost its core. Open the project again."))
        }
    }

    /// The works on the left, which can be hidden, and the map.
    private func split() -> NSSplitViewController {
        let split = NSSplitViewController()
        let list = NSHostingController(
            rootView: Sidebar(look: look, works: works) { [weak self] in self?.discard($0) })
        list.sizingOptions = []
        self.list = list.view
        let side = NSSplitViewItem(sidebarWithViewController: list)
        side.minimumThickness = 220
        side.maximumThickness = 340
        side.preferredThicknessFraction = 0.2
        let middle = NSViewController()
        middle.view = map
        split.addSplitViewItem(side)
        split.addSplitViewItem(NSSplitViewItem(viewController: middle))
        split.splitView.autosaveName = "works"
        return split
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
        follow()
        select()
    }

    private func show(_ project: Project) {
        map.show(project)
        window.subtitle = Self.summary(project)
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
        let wide = panel.widthAnchor.constraint(equalTo: map.widthAnchor)
        // Less than what holds the window and the sidebar at their sizes.
        wide.priority = NSLayoutConstraint.Priority(200)
        NSLayoutConstraint.activate([
            wide, panel.widthAnchor.constraint(lessThanOrEqualToConstant: WorkPanel.width + 32),
            panel.centerXAnchor.constraint(equalTo: map.centerXAnchor),
            panel.bottomAnchor.constraint(equalTo: map.bottomAnchor),
            panel.topAnchor.constraint(
                greaterThanOrEqualTo: map.safeAreaLayoutGuide.topAnchor, constant: 8),
        ])
    }

    @objc private func panelResized() { map.contentCovered = panel.frame.height }

    func windowWillClose(_ notification: Notification) {
        isOpen = false
        connection.close()
        onClose?()
    }

    /// Shows the project in `folder`, or how to open one.
    func show(_ folder: URL?) {
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(map)
        guard let folder else {
            window.title = "Dwim"
            invite()
            return
        }
        self.folder = folder
        empty?.removeFromSuperview()
        window.title = folder.lastPathComponent
        look.name = folder.lastPathComponent
        look.folder = folder
        look.color = Projects.color(of: folder)
        window.representedURL = folder
        read(folder)
    }

    private func read(_ folder: URL) {
        connection.send(.open(folder, since: Launch.since))
    }

    private func hear(_ message: Message) {
        works.hear(message)
        switch message {
        case .map(let project, let work):
            // One that was asked for before another work was shown is late.
            guard work == works.shown.name else { return }
            show(project)
            panel.isHidden = false
            if let folder, Projects.remembers { NSDocumentController.shared.noteNewRecentDocumentURL(folder) }
            onShown?(project)
            onShown = nil
        case .code(let code):
            self.code.show(code)
        case .agent(let work, .doing), .agent(let work, .over), .agent(let work, .failed):
            if work == works.shown.name { follow() }
        case .failed("open", _, let reason):
            refuse(reason)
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

    /// Says why the folder cannot be opened, and asks for another.
    private func refuse(_ reason: String) {
        guard let folder else { return }
        self.folder = nil
        window.representedURL = nil
        panel.isHidden = true
        invite()
        let alert = NSAlert()
        alert.messageText = "“\(folder.lastPathComponent)” can’t be opened"
        alert.informativeText = reason
        alert.beginSheetModal(for: window)
    }

    private static func summary(_ project: Project) -> String {
        let (files, change) = project.change
        let missing = project.missing > 0 ? " · \(project.missing) files missing from disk" : ""
        if files == 0 { return "No changes" + missing }
        let count = files == 1 ? "1 file changed" : "\(files) files changed"
        return "\(count)  +\(change.added) −\(change.removed)" + missing
    }

    // MARK: Menu

    @objc func reload(_ sender: Any?) { connection.send(.reload) }
    @objc func write(_ sender: Any?) { works.write() }
    @objc func newWork(_ sender: Any?) { works.new() }
    @objc func nextWork(_ sender: Any?) { works.step(1) }
    @objc func previousWork(_ sender: Any?) { works.step(-1) }
    @objc func nextChange(_ sender: Any?) { code.goToChange(forward: true) }
    @objc func previousChange(_ sender: Any?) { code.goToChange(forward: false) }
    @objc func stopWork(_ sender: Any?) { works.stop() }
    @objc func keepWork(_ sender: Any?) { works.keep() }

    /// Whether it is the window of the project in `folder`.
    func has(_ folder: URL) -> Bool {
        self.folder.map(Projects.path) == Projects.path(folder)
    }

    /// Brings the window to the front.
    func show() { window.makeKeyAndOrderFront(nil) }

    /// Discards what the agent did once the user has said so again: it
    /// cannot be brought back.
    @objc func discardWork(_ sender: Any?) { discard(works.shown) }

    private func discard(_ work: Work) {
        let files = work.changed.files
        guard files > 0 else { return works.discard(work) }
        let alert = NSAlert()
        alert.messageText =
            files == 1 ? "Discard the changes to 1 file?" : "Discard the changes to \(files) files?"
        alert.informativeText = "Your project stays as it is. You can’t undo this."
        alert.addButton(withTitle: "Discard").hasDestructiveAction = true
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { [works] answer in
            if answer == .alertFirstButtonReturn { works.discard(work) }
        }
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        switch item.action {
        case #selector(stopWork(_:)): works.shown.phase == .working
        case #selector(keepWork(_:)): works.shown.phase == .waiting && works.shown.changed.files > 0
        case #selector(discardWork(_:)): works.shown.phase == .waiting
        case #selector(nextChange(_:)), #selector(previousChange(_:)): !code.isHidden
        default: folder != nil
        }
    }

    private func invite() {
        empty?.removeFromSuperview()
        let view = NSHostingView(
            rootView: ContentUnavailableView {
                Label("Open a Project", systemImage: "folder")
            } description: {
                Text("Choose a folder that is in git.")
            } actions: {
                Button("Open…") {
                    NSApp.sendAction(#selector(AppDelegate.openProject(_:)), to: nil, from: nil)
                }
                .buttonStyle(.borderedProminent)
            })
        view.frame = map.bounds
        view.autoresizingMask = [.width, .height]
        map.addSubview(view)
        empty = view
    }

    // MARK: Toolbar

    private static let fit = NSToolbarItem.Identifier("fit")
    private static let again = NSToolbarItem.Identifier("reload")
    private static let new = NSToolbarItem.Identifier("new")

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [
            .toggleSidebar, .flexibleSpace, Self.new, .sidebarTrackingSeparator, .flexibleSpace,
            Self.again, Self.fit,
        ]
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar)
    }

    func toolbar(
        _ toolbar: NSToolbar, itemForItemIdentifier id: NSToolbarItem.Identifier,
        willBeInsertedIntoToolbar flag: Bool
    ) -> NSToolbarItem? {
        let item = NSToolbarItem(itemIdentifier: id)
        item.isBordered = true
        if id == Self.fit {
            item.label = "Show All"
            item.toolTip = "Show all of the project (⌘0)"
            item.image = NSImage(
                systemSymbolName: "arrow.up.left.and.down.right.and.arrow.up.right.and.down.left",
                accessibilityDescription: item.label)
            item.target = map
            item.action = #selector(MapView.showAll(_:))
        } else if id == Self.new {
            item.label = "New"
            item.toolTip = "Ask for something new (⌘N)"
            item.image = NSImage(
                systemSymbolName: "square.and.pencil", accessibilityDescription: item.label)
            item.target = self
            item.action = #selector(newWork(_:))
        } else {
            item.label = "Reload"
            item.toolTip = "Read the project again (⌘R)"
            item.image = NSImage(
                systemSymbolName: "arrow.clockwise", accessibilityDescription: item.label)
            item.target = self
            item.action = #selector(reload(_:))
        }
        return item
    }
}

/// What the app was started with.
enum Launch {
    /// The commit that changes are shown since.
    static var since: String {
        ProcessInfo.processInfo.environment["DWIM_SINCE"] ?? "HEAD"
    }
}
