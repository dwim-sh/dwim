import Client

/// What each part and file uses, and what it is used by.
public struct Links: Sendable {
    private var using: [String: [String]] = [:]
    private var used: [String: [String]] = [:]

    public init(_ project: Project) {
        for link in project.links { add(link.from, link.to) }
        for pair in project.uses ?? [] where pair.count == 2 { add(pair[0], pair[1]) }
    }

    /// The ids of what `id` uses: parts for a part, and files for a file.
    public func uses(_ id: String) -> [String] { using[id] ?? [] }

    /// The ids of what uses `id`.
    public func usedBy(_ id: String) -> [String] { used[id] ?? [] }

    private mutating func add(_ from: String, _ to: String) {
        using[from, default: []].append(to)
        used[to, default: []].append(from)
    }
}
