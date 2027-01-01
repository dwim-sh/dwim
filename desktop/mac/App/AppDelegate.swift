import AppKit
import Client

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private let core = Core()
    private lazy var appearance = Appearance(core: core)
    private lazy var setup = ModelSetup(core: core)
    private lazy var window = MainWindow(core: core, appearance: appearance, setup: setup)
    private lazy var settings = SettingsWindow(appearance: appearance, setup: setup)
    /// The folders to open once the app has begun.
    private var asked: [URL] = []
    private var hasBegun = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.mainMenu = MainMenu.make(delegate: self)
        window.show()
        NSApp.activate()
        let arguments = Array(CommandLine.arguments.dropFirst())
        #if !PUBLISHED
        if drive(arguments) { return }
        #endif
        begin(arguments)
    }

    /// Opens what was open the last time, and shows Welcome unless the user
    /// asked for a folder.
    private func begin(_ arguments: [String]) {
        Projects.remembers = true
        setup.run("status")
        if let named = arguments.first, !named.hasPrefix("-") { asked.append(URL(filePath: named)) }
        // What was asked for is opened last, which is the one that is shown.
        let folders = Projects.existing(Projects.open) + asked
        hasBegun = true
        folders.forEach { window.open($0) }
        if arguments.first == "--welcome" || asked.isEmpty { window.welcome() }
    }

    #if !PUBLISHED
    /// Has the app go through itself if the arguments ask for it. A
    /// published app cannot be made to ask the agent for something by
    /// whoever starts it.
    private func drive(_ arguments: [String]) -> Bool {
        guard let way = arguments.first, let folder = arguments.dropFirst().first else { return false }
        switch way {
        case "--measure":
            Measure.run(in: window.open(URL(filePath: folder)), into: arguments.dropFirst(2).first)
        case "--rehearse":
            // Several folders have a colon between them; it is done in the last.
            let panes = folder.split(separator: ":").map { window.open(URL(filePath: String($0))) }
            Rehearsal.run(in: panes[panes.count - 1], Array(arguments.dropFirst(2)))
        case "--rehearse-start":
            setup.run("status")
            window.rehearse(Array(arguments.dropFirst()))
        default: return false
        }
        return true
    }
    #endif

    func applicationWillTerminate(_ notification: Notification) { setup.cancel() }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    /// A folder dropped on the app, or chosen from the recent ones. The one
    /// that the app is started with comes before it has launched.
    func application(_ app: NSApplication, open urls: [URL]) {
        if hasBegun { urls.forEach { window.open($0) } } else { asked += urls }
    }

    @objc func openProject(_ sender: Any?) {
        if let folder = Projects.choose() { window.open(folder) }
    }

    @objc func showSettings(_ sender: Any?) {
        settings.show()
    }

    @objc func showWelcome(_ sender: Any?) { window.welcome() }

    @objc func showSite(_ sender: Any?) { browse("https://dwim.sh") }
    @objc func reportIssue(_ sender: Any?) { browse("https://github.com/dwim-sh/dwim/issues") }

    /// The licenses of what the app is made of, which come with it.
    @objc func showAcknowledgements(_ sender: Any?) {
        Bundle.main.url(forResource: "Acknowledgements", withExtension: "txt")
            .map { _ = NSWorkspace.shared.open($0) }
    }

    private func browse(_ address: String) {
        URL(string: address).map { _ = NSWorkspace.shared.open($0) }
    }
}
