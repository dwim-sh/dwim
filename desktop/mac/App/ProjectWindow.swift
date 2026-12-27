import AppKit
import Client
import Code
import Map
import SwiftUI

/// The window of a project.
@MainActor
final class ProjectWindow: NSObject, NSToolbarDelegate, NSWindowDelegate, NSMenuItemValidation {
    let map: MapView
    let work: Work
    private let agent = AgentLayer()
    private let code = CodeCard()
    private let connection: Connection
    private let panel: NSHostingView<WorkPanel>
    private let window: NSWindow
    private var empty: NSView?
    private(set) var folder: URL?
    /// Told when the project is on the screen.
    var onShown: ((Project) -> Void)?

    var isOpen: Bool { window.isVisible }

    init(core: Core, appearance: Appearance) {
        let connection = Connection(core)
        self.connection = connection
        map = MapView(layers: [
            LinksLayer(), PartsLayer(), ChangesLayer(), agent, AttentionLayer(),
        ])
        let work = Work { connection.send($0) }
        self.work = work
        let map = map
        panel = NSHostingView(
            rootView: WorkPanel(
                work: work,
                discard: { NSApp.sendAction(#selector(ProjectWindow.discardWork(_:)), to: nil, from: nil) },
                leave: { map.window?.makeFirstResponder(map) }))
        window = NSWindow(
            contentRect: CGRect(x: 0, y: 0, width: 1180, height: 760),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered, defer: false)
        super.init()
        window.isReleasedWhenClosed = false
        window.minSize = CGSize(width: 560, height: 400)
        window.contentView = map
        window.delegate = self
        lay(panel)
        map.onSelect = { [weak self] _ in self?.select() }
        map.content = code
        code.onNeed = { connection.send(.code($0)) }
        code.onOpen = { [weak self] in self?.work.reading = $0 }
        code.onSelect = { [weak self] file, lines in self?.select(lines, of: file) }
        window.tabbingMode = .preferred
        window.tabbingIdentifier = "project"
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
            hear(.failed(to: "core", reason: "Dwim lost its core. Open the project again."))
        }
    }

    /// Puts the panel at the bottom of the map, as tall as it needs to be.
    private func lay(_ panel: NSView) {
        map.covered = WorkPanel.height
        map.addSubview(panel)
        panel.postsFrameChangedNotifications = true
        NotificationCenter.default.addObserver(
            self, selector: #selector(panelResized), name: NSView.frameDidChangeNotification,
            object: panel)
        panel.isHidden = true
        panel.translatesAutoresizingMaskIntoConstraints = false
        let wide = panel.widthAnchor.constraint(equalTo: map.widthAnchor)
        // Less than what holds the window at its size.
        wide.priority = NSLayoutConstraint.Priority(400)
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
        connection.close()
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
        window.representedURL = folder
        read(folder)
    }

    private func read(_ folder: URL) {
        connection.send(.open(folder, since: Launch.since))
    }

    private func hear(_ message: Message) {
        work.hear(message)
        switch message {
        case .map(let project):
            map.show(project)
            panel.isHidden = false
            window.subtitle = Self.summary(project)
            if let folder { NSDocumentController.shared.noteNewRecentDocumentURL(folder) }
            onShown?(project)
            onShown = nil
        case .code(let code):
            self.code.show(code)
        case .agent(.doing(let step)):
            follow(step.file)
        case .agent(.over), .agent(.failed):
            follow(nil)
        case .closed:
            agent.clear()
            map.refresh()
        case .failed("open", let reason):
            refuse(reason)
        default:
            break
        }
    }

    private func follow(_ path: String?) {
        agent.go(to: path)
        map.refresh()
    }

    private func select() {
        let id = map.id(of: map.selected)
        work.about = id == "" ? nil : id
    }

    /// What is asked next is about the lines that are selected, if any are,
    /// and else about what is selected on the map.
    private func select(_ lines: ClosedRange<Int>?, of file: String) {
        guard let lines else { return select() }
        work.about =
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
    @objc func write(_ sender: Any?) { work.write() }
    @objc func nextChange(_ sender: Any?) { code.goToChange(forward: true) }
    @objc func previousChange(_ sender: Any?) { code.goToChange(forward: false) }
    @objc func stopWork(_ sender: Any?) { work.stop() }
    @objc func keepWork(_ sender: Any?) { work.keep() }

    /// Discards what the agent did once the user has said so again: it
    /// cannot be brought back.
    @objc func discardWork(_ sender: Any?) {
        let files = work.changed.files
        guard files > 0 else { return work.discard() }
        let alert = NSAlert()
        alert.messageText =
            files == 1 ? "Discard the changes to 1 file?" : "Discard the changes to \(files) files?"
        alert.informativeText = "Your project stays as it is. You can’t undo this."
        alert.addButton(withTitle: "Discard").hasDestructiveAction = true
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { [work] answer in
            if answer == .alertFirstButtonReturn { work.discard() }
        }
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        switch item.action {
        case #selector(stopWork(_:)): work.phase == .working
        case #selector(keepWork(_:)): work.phase == .waiting && work.changed.files > 0
        case #selector(discardWork(_:)): work.phase == .waiting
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

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.flexibleSpace, Self.again, Self.fit]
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
