import AppKit
import Client

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private let core = Core()
    private lazy var appearance = Appearance(core: core)
    private var windows: [ProjectWindow] = []
    private lazy var settings = SettingsWindow(appearance: appearance)

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.mainMenu = MainMenu.make(delegate: self)
        let arguments = CommandLine.arguments.dropFirst()
        if arguments.first == "--measure", let folder = arguments.dropFirst().first {
            Measure.run(in: open(URL(filePath: folder)), into: arguments.dropFirst(2).first)
        } else if arguments.first == "--rehearse", let folder = arguments.dropFirst().first {
            Rehearsal.run(in: open(URL(filePath: folder)), Array(arguments.dropFirst(2)))
        } else if let folder = arguments.first, !folder.hasPrefix("-") {
            open(URL(filePath: folder))
        } else if let last = NSDocumentController.shared.recentDocumentURLs.first {
            open(last)
        } else {
            open(nil)
        }
        NSApp.activate()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    /// A folder dropped on the app, or chosen from the recent ones.
    func application(_ app: NSApplication, open urls: [URL]) {
        urls.forEach { open($0) }
    }

    @objc func openProject(_ sender: Any?) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose a project's folder."
        guard panel.runModal() == .OK, let folder = panel.url else { return }
        open(folder)
    }

    @objc func showSettings(_ sender: Any?) {
        settings.show()
    }

    /// Opens the project in `folder`, in the window without one if there is
    /// one.
    @discardableResult
    private func open(_ folder: URL?) -> ProjectWindow {
        windows.removeAll { !$0.isOpen }
        let window =
            windows.first { $0.folder == nil }
            ?? ProjectWindow(core: core, appearance: appearance)
        if !windows.contains(where: { $0 === window }) { windows.append(window) }
        window.show(folder)
        return window
    }
}
