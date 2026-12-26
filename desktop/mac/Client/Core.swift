import AppKit
import Theme

/// The core, a program of its own beside the app's, which is asked for
/// everything but drawing.
public struct Core: Sendable {
    let program: URL

    /// What the core said was wrong.
    public struct Failure: LocalizedError {
        public let errorDescription: String?
    }

    /// The core that comes with the app.
    public init() {
        program =
            Bundle.main.url(forAuxiliaryExecutable: "dwim-desktop")
            ?? URL(filePath: CommandLine.arguments[0]).deletingLastPathComponent()
            .appending(path: "dwim-desktop")
    }

    /// The map of the project in `folder`, with what changed since the
    /// commit `since`.
    public func map(of folder: URL, since: String = "HEAD") async throws -> Project {
        try Message.project(in: await ask(["map", folder.path(percentEncoded: false), since]))
    }

    /// The colour themes to choose from, the system's first.
    public func themes() async throws -> [Theme] {
        [.system] + (try Message.themes(in: await ask(["themes"])))
    }

    private func ask(_ arguments: [String]) async throws -> Data {
        let program = program
        return try await Task.detached {
            let process = Process()
            let (output, errors) = (Pipe(), Pipe())
            process.executableURL = program
            process.arguments = arguments
            process.standardOutput = output
            process.standardError = errors
            try process.run()
            let said = try output.fileHandleForReading.readToEnd() ?? Data()
            let wrong = try errors.fileHandleForReading.readToEnd() ?? Data()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else {
                let text = String(decoding: wrong, as: UTF8.self)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                throw Failure(
                    errorDescription: text.replacingOccurrences(of: "error: ", with: "", options: .anchored))
            }
            return said
        }.value
    }
}

/// Reads the core's messages.
public enum Message {
    private struct Themes: Decodable {
        struct Theme: Decodable {
            let name: String
            let dark: Bool
            let colors: [String: String]
        }
        let themes: [Theme]
    }

    public static func project(in message: Data) throws -> Project {
        try JSONDecoder().decode(Project.self, from: message)
    }

    public static func themes(in message: Data) throws -> [Theme] {
        try JSONDecoder().decode(Themes.self, from: message).themes.map { theme in
            var colors: [Theme.Role: NSColor] = [:]
            for (name, hex) in theme.colors {
                if let role = Theme.Role(rawValue: name) { colors[role] = NSColor(hex: hex) }
            }
            return Theme(name: theme.name, dark: theme.dark, colors: colors)
        }
    }
}
