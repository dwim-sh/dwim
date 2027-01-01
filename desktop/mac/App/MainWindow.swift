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
    private let start = StartingPoint()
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
                newRequest: { [weak self] in self?.newWork(nil) },
                open: { [weak self] in
                    if let folder = Projects.choose() { self?.open(folder) }
                },
                show: { [weak self] in self?.show($0, $1) },
                delete: { [weak self] in self?.delete($0, in: $1) },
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

    /// Returns to Welcome while projects stay open in the sidebar.
    func welcome() {
        side?.isCollapsed = projects.all.isEmpty
        present(nil)
        show()
    }

    #if !PUBLISHED
    /// Goes through Welcome by itself, with a picture of each step.
    func rehearse(_ arguments: [String]) {
        // The size it is given here is not to be kept.
        window.setFrameAutosaveName("")
        start.offer(arguments.dropFirst(2).map { URL(filePath: $0) })
        welcome()
        StartRehearsal.run(in: window, arguments)
    }
    #endif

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
            pane.works.needsSetup = { [setup] in !setup.isReady }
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
        if pane == nil { offer() }
        projects.shown = pane
        let view = pane?.view ?? empty
        middle.subviews.forEach { $0.removeFromSuperview() }
        view.frame = middle.bounds
        view.autoresizingMask = [.width, .height]
        middle.addSubview(view)
        pane?.noteUse()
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
        for item in window.toolbar?.items ?? [] where item.itemIdentifier == Self.map {
            item.isHidden = projects.shown == nil
            let mapped = works?.mapped == true
            let label = mapped ? "Show Request" : "Show Map"
            item.image = NSImage(
                systemSymbolName: mapped ? "text.bubble" : "map", accessibilityDescription: label)
            item.toolTip = "\(label) (⇧⌘M)"
        }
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

    /// Has Welcome list the projects used last, then others that are open.
    private func offer() {
        guard Projects.remembers else { return }
        let recent = Projects.existing(NSDocumentController.shared.recentDocumentURLs)
        start.offer(recent + projects.all.map(\.folder))
    }

    private func invitation() -> NSView {
        NSHostingView(
            rootView: Welcome(
                setup: setup, start: start,
                open: { [weak self] in self?.open($0).works.new() },
                send: { [weak self] in self?.begin($0, text: $1) }
            )
            .modifier(ThemedPage(appearance: appearance)))
    }

    /// Keep the idea on Welcome if the folder cannot be opened.
    private func begin(_ folder: URL, text: String) {
        let pane = open(folder)
        let submit = { [weak pane, start] in
            guard let pane else { return }
            pane.works.start(text)
            start.clear(text)
        }
        if pane.works.next.map != nil { submit() } else { pane.onShown = { _ in submit() } }
    }

    // MARK: Menu

    private var works: Works? { projects.shown?.works }

    @objc func reload(_ sender: Any?) { projects.shown?.look(again: true) }
    @objc func toggleMap(_ sender: Any?) { works?.mapped.toggle() }
    @objc func showAll(_ sender: Any?) { projects.shown?.map.showAll(sender) }
    @objc func mapBack(_ sender: Any?) { projects.shown?.map.goBack() }
    @objc func mapForward(_ sender: Any?) { projects.shown?.map.goForward() }
    @objc func write(_ sender: Any?) { works?.write() }
    @objc func askAbout(_ sender: NSMenuItem) {
        if let text = sender.representedObject as? String { works?.quote(text) }
    }
    @objc func newWork(_ sender: Any?) {
        start.newRequest()
        welcome()
    }
    @objc func nextWork(_ sender: Any?) { works?.step(1) }
    @objc func previousWork(_ sender: Any?) { works?.step(-1) }
    @objc func nextChange(_ sender: Any?) { projects.shown?.goToChange(forward: true) }
    @objc func previousChange(_ sender: Any?) { projects.shown?.goToChange(forward: false) }
    @objc func stopWork(_ sender: Any?) { works?.stop() }
    @objc func closeProject(_ sender: Any?) { projects.shown.map(close) }
    @objc func goToProject(_ sender: NSMenuItem) { present(projects.all[sender.tag]) }

    @objc func deleteWork(_ sender: Any?) {
        if let pane = projects.shown { delete(pane.works.shown, in: pane) }
    }

    /// Deletes a work, once the user has said so again if that would lose
    /// changes that the project does not have.
    private func delete(_ work: Work, in pane: ProjectPane) {
        let files = work.changed.files
        guard files > 0, !work.landed else { return pane.works.delete(work) }
        let alert = NSAlert()
        alert.messageText = "Delete this request?"
        alert.informativeText =
            "Its changes to \(files == 1 ? "1 file" : "\(files) files") are not in your project and will be lost."
        alert.addButton(withTitle: "Delete").hasDestructiveAction = true
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { answer in
            if answer == .alertFirstButtonReturn { pane.works.delete(work) }
        }
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        if item.action == #selector(newWork(_:)) { return true }
        if item.action == #selector(goToProject(_:)) { return projects.all.indices.contains(item.tag) }
        guard let pane = projects.shown else { return false }
        let work = pane.works.shown
        return switch item.action {
        case #selector(showAll(_:)): pane.works.mapped
        case #selector(mapBack(_:)): pane.works.mapped && pane.map.canGoBack
        case #selector(mapForward(_:)): pane.works.mapped && pane.map.canGoForward
        case #selector(stopWork(_:)): work.canStop
        case #selector(deleteWork(_:)): work.canDelete
        case #selector(nextChange(_:)), #selector(previousChange(_:)): pane.isReading
        default: true
        }
    }

    // MARK: Toolbar

    private static let map = NSToolbarItem.Identifier("map")
    private static let home = NSToolbarItem.Identifier("home")

    func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [.toggleSidebar, Self.home, .sidebarTrackingSeparator, .flexibleSpace, Self.map]
    }

    func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar)
    }

    func toolbar(
        _ toolbar: NSToolbar, itemForItemIdentifier id: NSToolbarItem.Identifier,
        willBeInsertedIntoToolbar flag: Bool
    ) -> NSToolbarItem? {
        switch id {
        case Self.home:
            let item = button(id, "Welcome", "house", tip: "Welcome to Dwim (⇧⌘0)")
            item.action = #selector(AppDelegate.showWelcome(_:))
            item.target = NSApp.delegate
            return item
        case Self.map:
            let item = button(id, "Map", "map", tip: "Show or hide the map (⇧⌘M)")
            item.isBordered = true
            item.action = #selector(toggleMap(_:))
            item.target = self
            return item
        default: return nil
        }
    }

    private func button(
        _ id: NSToolbarItem.Identifier, _ label: String, _ symbol: String, tip: String
    ) -> NSToolbarItem {
        let item = NSToolbarItem(itemIdentifier: id)
        item.label = label
        item.toolTip = tip
        item.image = NSImage(systemSymbolName: symbol, accessibilityDescription: label)
        return item
    }
}
