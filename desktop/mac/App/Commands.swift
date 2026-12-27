import Foundation
import Observation

/// The commands that were run in a project, the last one first.
@MainActor @Observable
final class Commands {
    private(set) var all: [String]
    @ObservationIgnored private let path: String
    private static let key = "commands"
    private static let most = 10

    init(_ folder: URL) {
        path = Projects.path(folder)
        all = Self.kept[path] ?? []
    }

    func add(_ command: String) {
        let command = command.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !command.isEmpty else { return }
        all = Array(([command] + all.filter { $0 != command }).prefix(Self.most))
        guard Projects.remembers else { return }
        var kept = Self.kept
        kept[path] = all
        UserDefaults.standard.set(kept, forKey: Self.key)
    }

    private static var kept: [String: [String]] {
        UserDefaults.standard.dictionary(forKey: key) as? [String: [String]] ?? [:]
    }
}
