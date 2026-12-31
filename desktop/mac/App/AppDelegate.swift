import AppKit
import Client

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private let core = Core()
    private lazy var appearance = Appearance(core: core)
    private lazy var setup = ModelSetup(core: core)
    private lazy var window = MainWindow(core: core, appearance: appearance, setup: setup)
    private lazy var settings = SettingsWindow(appearance: appearance, setup: setup)

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.mainMenu = MainMenu.make(delegate: self)
        window.show()
        let arguments = CommandLine.arguments.dropFirst()
        if arguments.first == "--measure", let folder = arguments.dropFirst().first {
            Measure.run(in: window.open(URL(filePath: folder)), into: arguments.dropFirst(2).first)
        } else if arguments.first == "--rehearse", let folder = arguments.dropFirst().first {
            // Several folders have a colon between them; it is done in the last.
            let panes = folder.split(separator: ":").map { window.open(URL(filePath: String($0))) }
            Rehearsal.run(in: panes[panes.count - 1], Array(arguments.dropFirst(2)))
        } else {
            Projects.remembers = true
            setup.run("status")
            let named = arguments.first.flatMap { $0.hasPrefix("-") ? nil : URL(filePath: $0) }
            let last = NSDocumentController.shared.recentDocumentURLs.prefix(1)
            let before = Projects.open.filter { FileManager.default.fileExists(atPath: $0.path) }
            let folders = (before.isEmpty && named == nil ? Array(last) : before) + [named]
            folders.compactMap { $0 }.forEach { window.open($0) }
            if arguments.first == "--welcome" { window.welcome() }
        }
        NSApp.activate()
    }

    func applicationWillTerminate(_ notification: Notification) { setup.cancel() }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    /// A folder dropped on the app, or chosen from the recent ones.
    func application(_ app: NSApplication, open urls: [URL]) {
        urls.forEach { window.open($0) }
    }

    @objc func openProject(_ sender: Any?) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose a project's folder."
        guard panel.runModal() == .OK, let folder = panel.url else { return }
        window.open(folder)
    }

    @objc func showSettings(_ sender: Any?) {
        settings.show()
    }

    @objc func showWelcome(_ sender: Any?) { window.welcome() }
}
