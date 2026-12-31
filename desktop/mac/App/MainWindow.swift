import AppKit
import Client
import Map
import Observation
import SwiftUI

/// The projects that are open, and the one that is shown.
@MainActor @Observable
final class OpenProjects {
    var all: [ProjectPane] = []
    var shown: ProjectPane?
}

/// The window: all the projects and their works on the left, and the map
/// of the one that is shown, which goes on under them.
@MainActor
final class MainWindow: NSObject, NSToolbarDelegate, NSWindowDelegate, NSMenuItemValidation {
    private let projects = OpenProjects()
    private let core: Core
    private let appearance: Appearance
    private let setup: ModelSetup
    private let window: NSWindow
    private let middle = NSView()
    private var side: NSSplitViewItem?
    /// Whether the list was hidden because the window became small.
    private var tucked = false
    private var isSmall = false
    /// The width of a window that has room for the list and the map.
    private static let roomy: CGFloat = 760
    private lazy var empty = invitation()

    init(core: Core, appearance: Appearance, setup: ModelSetup) {
        self.setup = setup
        self.core = core
        self.appearance = appearance
        window = NSWindow(
            contentRect: CGRect(x: 0, y: 0, width: 1180, height: 760),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered, defer: false)
        super.init()
        window.isReleasedWhenClosed = false
        window.tabbingMode = .disallowed
        window.minSize = CGSize(width: 560, height: 400)
        window.contentViewController = split()
        window.setContentSize(CGSize(width: 1180, height: 760))
        window.delegate = self
        let toolbar = NSToolbar(identifier: "main")
        toolbar.delegate = self
        toolbar.displayMode = .iconOnly
        window.toolbar = toolbar
        window.toolbarStyle = .unified
        // What is under it has the colours of the theme.
        window.titlebarAppearsTransparent = true
        window.titlebarSeparatorStyle = .none
        window.center()
        window.setFrameAutosaveName("main")
        present(nil)
        fitList()
    }

    private func split() -> NSSplitViewController {
        let split = NSSplitViewController()
        let list = NSHostingController(
            rootView: Sidebar(
                projects: projects,
                show: { [weak self] in self?.show($0, $1) },
                discard: { [weak self] in self?.discard($0, in: $1) },
                close: { [weak self] in self?.close($0) },
                moved: { [weak self] in self?.remember() }))
        list.sizingOptions = []
        let side = NSSplitViewItem(sidebarWithViewController: list)
        self.side = side
        side.minimumThickness = 200
        side.maximumThickness = 320
        side.preferredThicknessFraction = 0.18
        let controller = NSViewController()
        controller.view = middle
        let item = NSSplitViewItem(viewController: controller)
        if #available(macOS 26.0, *) { item.automaticallyAdjustsSafeAreaInsets = true }
        split.addSplitViewItem(side)
        split.addSplitViewItem(item)
        split.splitView.autosaveName = "main"
        return split
    }

    // MARK: Projects

    func show() { window.makeKeyAndOrderFront(nil) }

    /// Returns to setup and the example while projects stay open in the sidebar.
    func welcome() {
        side?.isCollapsed = projects.all.isEmpty
        present(nil)
        show()
    }

    /// Opens the project in `folder`, or goes to it if it is open.
    @discardableResult
    func open(_ folder: URL) -> ProjectPane {
        let path = Projects.path(folder)
        if let pane = projects.all.first(where: { Projects.path($0.folder) == path }) {
            show(pane, nil)
            return pane
        }
        let pane = ProjectPane(folder, core: core, appearance: appearance)
        if Projects.remembers {
            pane.works.needsSetup = { [setup] in setup.status?.first != false }
        }
        pane.onTitle = { [weak self, weak pane] in
            if let self, pane === projects.shown { title() }
        }
        pane.onRefused = { [weak self, weak pane] reason in
            guard let self, let pane else { return }
            close(pane)
            let alert = NSAlert()
            alert.messageText = "“\(folder.lastPathComponent)” can’t be opened"
            alert.informativeText = reason
            alert.beginSheetModal(for: window)
        }
        if projects.all.isEmpty && !isSmall { side?.isCollapsed = false }
        projects.all.append(pane)
        present(pane)
        remember()
        return pane
    }

    /// Shows a project, or one of its works.
    private func show(_ pane: ProjectPane, _ work: Work?) {
        pane.works.show(work)
        if pane !== projects.shown { present(pane) }
    }

    private func close(_ pane: ProjectPane) {
        guard let at = projects.all.firstIndex(where: { $0 === pane }) else { return }
        pane.close()
        projects.all.remove(at: at)
        if pane === projects.shown {
            present(projects.all.isEmpty ? nil : projects.all[min(at, projects.all.count - 1)])
        }
        remember()
    }

    /// Puts the map of `pane` in the window, or how to open a project.
    private func present(_ pane: ProjectPane?) {
        if projects.all.isEmpty { side?.isCollapsed = true }
        projects.shown = pane
        let view = pane?.view ?? empty
        middle.subviews.forEach { $0.removeFromSuperview() }
        view.frame = middle.bounds
        view.autoresizingMask = [.width, .height]
        middle.addSubview(view)
        if pane?.works.mapped == true {
            window.makeFirstResponder(pane?.map)
        } else {
            pane?.works.write()
        }
        title()
    }

    private func title() {
        window.title = projects.shown?.look.name ?? "Dwim"
        window.subtitle = projects.shown?.subtitle ?? ""
        window.representedURL = projects.shown?.folder
    }

    private func remember() {
        if Projects.remembers { Projects.open = projects.all.map(\.folder) }
    }

    func windowWillClose(_ notification: Notification) {
        projects.all.forEach { $0.close() }
    }

    func windowDidResize(_ notification: Notification) { fitList() }

    /// Hides the list when the window becomes too small for it, and brings
    /// it back with the room. The user can still show it in between.
    private func fitList() {
        guard let side else { return }
        let small = window.frame.width < Self.roomy
        guard small != isSmall else { return }
        isSmall = small
        if small {
            // A list that the user has hidden is not to come back by itself.
            tucked = !side.isCollapsed
            side.isCollapsed = true
        } else if tucked {
            side.isCollapsed = false
        }
    }

    func windowDidBecomeKey(_ notification: Notification) {
        projects.shown?.look()
    }

    private func invitation() -> NSView {
        NSHostingView(rootView: Welcome(setup: setup) { [weak self] in self?.tryExample($0) })
    }

    private func tryExample(_ report: SalesReport) {
        do {
            let folder = URL.applicationSupportDirectory.appending(path: "Dwim/Examples")
                .appending(path: UUID().uuidString).appending(path: "Ridgeline Supply")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try report.csv.write(
                to: folder.appending(path: "orders.csv"), atomically: true, encoding: .utf8)
            let pane = open(folder)
            pane.works.exampleFolder = folder
            pane.onShown = { [weak pane] _ in
                guard let pane else { return }
                let work = pane.works.shown
                work.report = report
                work.draft = report.request
                pane.works.ask()
            }
        } catch {
            NSApp.presentError(error)
        }
    }

    // MARK: Menu

    private var works: Works? { projects.shown?.works }

    @objc func reload(_ sender: Any?) { projects.shown?.look(again: true) }
    @objc func toggleMap(_ sender: Any?) { works?.mapped.toggle() }
    @objc func showAll(_ sender: Any?) { projects.shown?.map.showAll(sender) }
    @objc func write(_ sender: Any?) { works?.write() }
    @objc func newWork(_ sender: Any?) { works?.new() }
    @objc func nextWork(_ sender: Any?) { works?.step(1) }
    @objc func previousWork(_ sender: Any?) { works?.step(-1) }
    @objc func nextChange(_ sender: Any?) { projects.shown?.goToChange(forward: true) }
    @objc func previousChange(_ sender: Any?) { projects.shown?.goToChange(forward: false) }
    @objc func stopWork(_ sender: Any?) { works?.stop() }
    @objc func keepWork(_ sender: Any?) { works?.keep() }
    @objc func closeProject(_ sender: Any?) { projects.shown.map(close) }
    @objc func goToProject(_ sender: NSMenuItem) { present(projects.all[sender.tag]) }

    @objc func discardWork(_ sender: Any?) {
        if let pane = projects.shown { discard(pane.works.shown, in: pane) }
    }

    /// Discards what the agent did once the user has said so again: it
    /// cannot be brought back.
    private func discard(_ work: Work, in pane: ProjectPane) {
        let files = work.changed.files
        guard files > 0 else { return pane.works.discard(work) }
        let alert = NSAlert()
        alert.messageText =
            files == 1 ? "Discard the changes to 1 file?" : "Discard the changes to \(files) files?"
        alert.informativeText = "Your project stays as it is. You can’t undo this."
        alert.addButton(withTitle: "Discard").hasDestructiveAction = true
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { answer in
            if answer == .alertFirstButtonReturn { pane.works.discard(work) }
        }
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        if item.action == #selector(goToProject(_:)) { return projects.all.indices.contains(item.tag) }
        guard let pane = projects.shown else { return false }
        let work = pane.works.shown
        return switch item.action {
        case #selector(showAll(_:)): pane.works.mapped
        case #selector(stopWork(_:)): work.phase == .working
        case #selector(keepWork(_:)): work.phase == .waiting && work.changed.files > 0
        case #selector(discardWork(_:)): work.phase == .waiting
        case #selector(nextChange(_:)), #selector(previousChange(_:)): pane.isReading
        default: true
        }
    }

    // MARK: Toolbar

    private static let map = NSToolbarItem.Identifier("map")
    private static let home = NSToolbarItem.Identifier("home")
    private static let add = NSToolbarItem.Identifier("add")

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.toggleSidebar, Self.home, .flexibleSpace, Self.add, .sidebarTrackingSeparator, .flexibleSpace, Self.map]
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar)
    }

    func toolbar(
        _ toolbar: NSToolbar, itemForItemIdentifier id: NSToolbarItem.Identifier,
        willBeInsertedIntoToolbar flag: Bool
    ) -> NSToolbarItem? {
        if id == Self.home {
            let item = NSToolbarItem(itemIdentifier: id)
            item.label = "Welcome"
            item.toolTip = "Model setup and first example (⇧⌘0)"
            item.image = NSImage(systemSymbolName: "house", accessibilityDescription: item.label)
            item.action = #selector(AppDelegate.showWelcome(_:))
            item.target = NSApp.delegate
            return item
        }
        if id == Self.add {
            let item = NSMenuToolbarItem(itemIdentifier: id)
            item.label = "Add"
            item.toolTip = "Open a project, or ask for something new"
            item.image = NSImage(systemSymbolName: "plus", accessibilityDescription: item.label)
            item.showsIndicator = false
            let menu = NSMenu()
            menu.addItem(
                withTitle: "New Request", action: #selector(newWork(_:)), keyEquivalent: ""
            ).target = self
            menu.addItem(
                withTitle: "Open Project…", action: #selector(AppDelegate.openProject(_:)),
                keyEquivalent: "")
            item.menu = menu
            return item
        }
        let item = NSToolbarItem(itemIdentifier: id)
        item.isBordered = true
        item.label = "Map"
        item.toolTip = "Show or hide the map (⇧⌘M)"
        item.image = NSImage(
            systemSymbolName: "map",
            accessibilityDescription: item.label)
        item.target = self
        item.action = #selector(toggleMap(_:))
        return item
    }
}
