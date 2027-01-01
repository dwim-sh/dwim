import Client
import SwiftUI

/// A first look based on the local map. Opening a folder never needs
/// to send its contents to a model.
struct ProjectOverview {
    let name: String
    let count: Int
    let languages: [String]

    init(_ project: Project) {
        name = project.name
        let files = project.parts.flatMap(\.files).filter { !$0.gone }
        count = files.count
        var lines: [String: Int] = [:]
        for file in files {
            let ext = (file.id as NSString).pathExtension.lowercased()
            if let language = Self.names[ext] {
                lines[language, default: 0] += file.lines
            }
        }
        languages = lines.keys.sorted {
            let a = lines[$0, default: 0]
            let b = lines[$1, default: 0]
            return a == b ? $0 < $1 : a > b
        }.prefix(3).map { $0 }
    }

    /// The project in a line.
    var summary: String {
        if count == 0 { return "No files on the map yet" }
        let files = count == 1 ? "1 file" : "\(count.formatted()) files"
        return (["\(files) on the map"] + languages).joined(separator: "  ·  ")
    }

    private static let names = [
        "rs": "Rust", "swift": "Swift", "py": "Python", "go": "Go", "rb": "Ruby",
        "js": "JavaScript", "jsx": "JavaScript", "ts": "TypeScript", "tsx": "TypeScript",
        "html": "HTML", "css": "CSS", "java": "Java", "kt": "Kotlin", "cpp": "C++",
        "c": "C", "cs": "C#", "php": "PHP", "sh": "Shell", "dart": "Dart",
    ]
}

/// What can be done in a project at once, without a word written.
struct ProjectStart: View {
    let overview: ProjectOverview
    let works: Works
    static let tour = """
        Give me a brief tour of this project. Explain what it does, where it starts \
        and which files I should look at first. Don’t change anything.
        """
    static let run = """
        Find the documented way to run this project and show me the result. \
        Don’t change source files. If it’s unclear how to run it, explain what’s needed.
        """

    var body: some View {
        if overview.count > 0 {
            VStack(spacing: 2) {
                StartRow(
                    icon: "safari", title: "Show me around",
                    detail: "What it does and which files to read first"
                ) { suggest(Self.tour) }
                StartRow(
                    icon: "play", title: "Run it", detail: "Find how it starts and show the result"
                ) { suggest(Self.run) }
                StartRow(
                    icon: "map", title: "View map", detail: "Every file and what it links to",
                    hint: "⇧⌘M"
                ) { works.mapped = true }
            }
        }
    }

    private func suggest(_ text: String) {
        if !works.suggest(text) { NSApp.showSettings() }
    }
}
