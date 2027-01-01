import AppKit

/// What is kept of the projects from one day to the next: which were open,
/// and the colour that tells each from the others.
@MainActor
enum Projects {
    static let colors: [(name: String, color: NSColor)] = [
        ("Teal", .systemTeal), ("Purple", .systemPurple), ("Pink", .systemPink),
        ("Green", .systemGreen), ("Yellow", .systemYellow), ("Indigo", .systemIndigo),
        ("Brown", .systemBrown), ("Red", .systemRed),
    ]
    private static let kept = UserDefaults.standard

    /// Whether it is a user who opens them, to find them again.
    static var remembers = false

    /// The ones that were open last.
    static var open: [URL] {
        get { (kept.stringArray(forKey: "openProjects") ?? []).map { URL(filePath: $0) } }
        set { kept.set(newValue.map(path), forKey: "openProjects") }
    }

    /// Those of `folders` that are still there.
    static func existing(_ folders: [URL]) -> [URL] {
        folders.filter { FileManager.default.fileExists(atPath: path($0)) }
    }

    /// The colour of the project in `folder`, by its place in the list: one
    /// that the fewest others have, unless the user chose it.
    static func color(of folder: URL) -> Int {
        var all = colorsKept
        if let color = all[path(folder)], colors.indices.contains(color) { return color }
        let color = colors.indices.min { one, other in
            all.values.count { $0 == one } < all.values.count { $0 == other }
        }
        all[path(folder)] = color
        colorsKept = all
        return color ?? 0
    }

    private static var colorsKept = Dictionary(
        (kept.dictionary(forKey: "projectColors") as? [String: Int] ?? [:])
            .map { (path(URL(filePath: $0)), $1) },
        uniquingKeysWith: { one, _ in one })
    {
        didSet { if remembers { kept.set(colorsKept, forKey: "projectColors") } }
    }

    static func setColor(_ color: Int, of folder: URL) {
        colorsKept[path(folder)] = color
    }

    /// Has the user choose a project's folder, or make one.
    static func choose() -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.message = "Choose the project to work in, or create a new folder."
        panel.prompt = "Choose Folder"
        return panel.runModal() == .OK ? panel.url : nil
    }

    /// The same for a folder however its path was written.
    static func path(_ folder: URL) -> String {
        let path = folder.standardizedFileURL.path(percentEncoded: false)
        return path.count > 1 && path.hasSuffix("/") ? String(path.dropLast()) : path
    }
}
