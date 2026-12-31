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
            let a = lines[$0, default: 0], b = lines[$1, default: 0]
            return a == b ? $0 < $1 : a > b
        }.prefix(3).map { $0 }
    }

    private static let names = [
        "rs": "Rust", "swift": "Swift", "py": "Python", "go": "Go", "rb": "Ruby",
        "js": "JavaScript", "jsx": "JavaScript", "ts": "TypeScript", "tsx": "TypeScript",
        "html": "HTML", "css": "CSS", "java": "Java", "kt": "Kotlin", "cpp": "C++",
        "c": "C", "cs": "C#", "php": "PHP", "sh": "Shell", "dart": "Dart",
    ]
}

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
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 12) {
                Image(nsImage: NSWorkspace.shared.icon(for: .folder))
                    .resizable().frame(width: 50, height: 50).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text(overview.name).font(.title.weight(.semibold))
                        .lineLimit(1).truncationMode(.middle)
                    Text(summary).foregroundStyle(.secondary).lineLimit(2)
                }
                Spacer()
            }
            if overview.count > 0 && works.shown.text.isEmpty {
                HStack(spacing: 10) {
                    Button("Show me around", systemImage: "safari") {
                        suggest(Self.tour)
                    }
                    Button("Run it", systemImage: "play") {
                        suggest(Self.run)
                    }
                    Button("View map", systemImage: "map") { works.mapped = true }
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
            }
        }
    }

    private var summary: String {
        if overview.count == 0 { return "No files on the map yet. What would you like to build?" }
        let count = overview.count == 1 ? "1 file" : "\(overview.count.formatted()) files"
        return (["\(count) on the map"] + overview.languages).joined(separator: "  ·  ")
    }

    func suggest(_ text: String) {
        if works.needsSetup() {
            works.shown.draft = text
            works.write()
            NSApp.sendAction(#selector(AppDelegate.showSettings(_:)), to: nil, from: nil)
        } else {
            works.start(text)
        }
    }
}
