import AppKit
import Map

/// The menu bar, with the items and shortcuts Mac apps have.
@MainActor
enum MainMenu {
    static func make(delegate: AppDelegate) -> NSMenu {
        let menu = NSMenu()
        let services = NSMenu()
        NSApp.servicesMenu = services
        add(
            "Dwim", to: menu,
            [
                item("About Dwim", #selector(NSApplication.orderFrontStandardAboutPanel(_:))),
                .separator(),
                item(
                    "Welcome to Dwim", #selector(AppDelegate.showWelcome(_:)), "0",
                    [.command, .shift], target: delegate),
                item("Settings…", #selector(AppDelegate.showSettings(_:)), ",", target: delegate),
                .separator(),
                item("Services", nil, submenu: services),
                .separator(),
                item("Hide Dwim", #selector(NSApplication.hide(_:)), "h"),
                item(
                    "Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h",
                    [.command, .option]),
                item("Show All", #selector(NSApplication.unhideAllApplications(_:))),
                .separator(),
                item("Quit Dwim", #selector(NSApplication.terminate(_:)), "q"),
            ])
        add(
            "File", to: menu,
            [
                item("New Request", #selector(MainWindow.newWork(_:)), "n"),
                item("Open…", #selector(AppDelegate.openProject(_:)), "o", target: delegate),
                .separator(),
                item(
                    "Close Project", #selector(MainWindow.closeProject(_:)), "W",
                    [.command, .shift]),
                item("Close Window", #selector(NSWindow.performClose(_:)), "w"),
            ])
        add(
            "Edit", to: menu,
            [
                item("Undo", Selector(("undo:")), "z"),
                item("Redo", Selector(("redo:")), "Z", [.command, .shift]),
                .separator(),
                item("Cut", #selector(NSText.cut(_:)), "x"),
                item("Copy", #selector(NSText.copy(_:)), "c"),
                item("Paste", #selector(NSText.paste(_:)), "v"),
                item("Select All", #selector(NSText.selectAll(_:)), "a"),
            ])
        add(
            "View", to: menu,
            [
                item(
                    "Show or Hide Sidebar",
                    #selector(NSSplitViewController.toggleSidebar(_:)), "s",
                    [.command, .control]),
                item("Reload", #selector(MainWindow.reload(_:)), "r"),
                .separator(),
                item(
                    "Show or Hide Map", #selector(MainWindow.toggleMap(_:)), "M",
                    [.command, .shift]),
                item("Back in Map", #selector(MainWindow.mapBack(_:)), "\u{F702}", [.command, .option]),
                item(
                    "Forward in Map", #selector(MainWindow.mapForward(_:)), "\u{F703}", [.command, .option]),
                item("Show All", #selector(MainWindow.showAll(_:)), "0"),
                item("Zoom In", #selector(MapView.zoomIn(_:)), "+"),
                item("Zoom Out", #selector(MapView.zoomOut(_:)), "-"),
                .separator(),
                item("Next Change", #selector(MainWindow.nextChange(_:)), "]"),
                item("Previous Change", #selector(MainWindow.previousChange(_:)), "["),
                .separator(),
                item(
                    "Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f",
                    [.command, .control]),
            ])
        add(
            "Work", to: menu,
            [
                item("Ask", #selector(MainWindow.write(_:)), "k"),
                item(
                    "Next", #selector(MainWindow.nextWork(_:)), "\u{F701}",
                    [.command, .option]),
                item(
                    "Previous", #selector(MainWindow.previousWork(_:)), "\u{F700}",
                    [.command, .option]),
                .separator(),
                item("Stop", #selector(MainWindow.stopWork(_:)), "."),
                .separator(),
                item("Delete Request", #selector(MainWindow.deleteWork(_:))),
            ])
        NSApp.windowsMenu = add(
            "Window", to: menu,
            [
                item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
                item("Zoom", #selector(NSWindow.performZoom(_:))),
                .separator(),
            ]
                + (0..<9).map { at in
                    let item = item(
                        "Project \(at + 1)", #selector(MainWindow.goToProject(_:)), "\(at + 1)")
                    item.tag = at
                    return item
                })
        // The menu the system puts its search of the others in.
        NSApp.helpMenu = add(
            "Help", to: menu,
            [
                item("Dwim Website", #selector(AppDelegate.showSite(_:)), target: delegate),
                item("Report an Issue…", #selector(AppDelegate.reportIssue(_:)), target: delegate),
                .separator(),
                item("Acknowledgements", #selector(AppDelegate.showAcknowledgements(_:)), target: delegate),
            ])
        return menu
    }

    @discardableResult
    private static func add(_ title: String, to bar: NSMenu, _ items: [NSMenuItem]) -> NSMenu {
        let menu = NSMenu(title: title)
        menu.items = items
        bar.addItem(item(title, nil, submenu: menu))
        return menu
    }

    private static func item(
        _ title: String, _ action: Selector?, _ key: String = "",
        _ modifiers: NSEvent.ModifierFlags = .command, target: AnyObject? = nil,
        submenu: NSMenu? = nil
    ) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
        item.keyEquivalentModifierMask = modifiers
        item.target = target
        item.submenu = submenu
        return item
    }
}
