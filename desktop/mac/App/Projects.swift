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

    /// The colour of the project in `folder`, by its place in the list: one
    /// that the fewest others have, unless the user chose it.
    static func color(of folder: URL) -> Int {
        var all = kept.dictionary(forKey: "projectColors") as? [String: Int] ?? [:]
        if let color = all[path(folder)], colors.indices.contains(color) { return color }
        let color = colors.indices.min { one, other in
            all.values.count { $0 == one } < all.values.count { $0 == other }
        }
        all[path(folder)] = color
        if remembers { kept.set(all, forKey: "projectColors") }
        return color ?? 0
    }

    static func setColor(_ color: Int, of folder: URL) {
        var all = kept.dictionary(forKey: "projectColors") as? [String: Int] ?? [:]
        all[path(folder)] = color
        kept.set(all, forKey: "projectColors")
    }

    static func path(_ folder: URL) -> String {
        folder.standardizedFileURL.path(percentEncoded: false)
    }
}
