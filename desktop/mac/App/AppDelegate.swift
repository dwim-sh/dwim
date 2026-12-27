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
            // Several folders have a colon between them; it is done in the last.
            let windows = folder.split(separator: ":").map { open(URL(filePath: String($0))) }
            Rehearsal.run(in: windows[windows.count - 1], Array(arguments.dropFirst(2)))
        } else {
            Projects.remembers = true
            let named = arguments.first.flatMap { $0.hasPrefix("-") ? nil : URL(filePath: $0) }
            let last = NSDocumentController.shared.recentDocumentURLs.prefix(1)
            let before = Projects.open.filter { FileManager.default.fileExists(atPath: $0.path) }
            let folders = (before.isEmpty && named == nil ? Array(last) : before) + [named]
            folders.compactMap { $0 }.forEach { open($0) }
            if windows.isEmpty { open(nil) }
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
        if let folder, let window = windows.first(where: { $0.has(folder) }) {
            window.show()
            return window
        }
        let window =
            windows.first { $0.folder == nil }
            ?? ProjectWindow(core: core, appearance: appearance)
        if !windows.contains(where: { $0 === window }) { windows.append(window) }
        window.onClose = { [weak self, weak window] in
            self?.windows.removeAll { $0 === window }
            self?.remember()
        }
        window.show(folder)
        remember()
        return window
    }

    private func remember() {
        if Projects.remembers { Projects.open = windows.compactMap(\.folder) }
    }
}
