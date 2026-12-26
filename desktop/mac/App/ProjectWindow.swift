import AppKit
import Client
import Map
import SwiftUI

/// The window of a project.
@MainActor
final class ProjectWindow: NSObject, NSToolbarDelegate {
    let map = MapView(layers: [LinksLayer(), PartsLayer(), ChangesLayer(), AttentionLayer()])
    private let core: Core
    private let window: NSWindow
    private var empty: NSView?
    private(set) var folder: URL?
    /// Told when the project is on the screen.
    var onShown: ((Project) -> Void)?

    var isOpen: Bool { window.isVisible }

    init(core: Core, appearance: Appearance) {
        self.core = core
        window = NSWindow(
            contentRect: CGRect(x: 0, y: 0, width: 1180, height: 760),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered, defer: false)
        super.init()
        window.isReleasedWhenClosed = false
        window.minSize = CGSize(width: 560, height: 400)
        window.contentView = map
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

    @objc func reload(_ sender: Any?) {
        if let folder { read(folder) }
    }

    private func read(_ folder: URL) {
        Task {
            do {
                let project = try await core.map(of: folder, since: Launch.since)
                map.show(project)
                window.subtitle = Self.summary(project)
                NSDocumentController.shared.noteNewRecentDocumentURL(folder)
                onShown?(project)
            } catch {
                self.folder = nil
                window.representedURL = nil
                invite()
                let alert = NSAlert()
                alert.messageText = "“\(folder.lastPathComponent)” can’t be opened"
                alert.informativeText = error.localizedDescription
                await alert.beginSheetModal(for: window)
            }
        }
    }

    private static func summary(_ project: Project) -> String {
        let (files, change) = project.change
        let missing = project.missing > 0 ? " · \(project.missing) files missing from disk" : ""
        if files == 0 { return "No changes" + missing }
        return "\(files) files changed  +\(change.added) −\(change.removed)" + missing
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
