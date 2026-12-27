import CoreGraphics

/// What a project is made of, as the core says. Fields the app does not
/// know are ignored, so the core can say more before the app shows it.
public struct Project: Decodable, Sendable {
    public let name: String
    public let parts: [Part]
    public let links: [Link]
    /// How many files git has that are gone from the disk.
    public let missing: Int
    /// What changed in files that are not on the map.
    public let elsewhere: [Elsewhere]

    public init(
        name: String, parts: [Part], links: [Link], missing: Int = 0, elsewhere: [Elsewhere] = []
    ) {
        self.name = name
        self.parts = parts
        self.links = links
        self.missing = missing
        self.elsewhere = elsewhere
    }

    /// The lines added and removed in all of it, and in how many files.
    public var change: (files: Int, change: Change) {
        let changes = parts.flatMap(\.files).compactMap(\.change) + elsewhere.map(\.change)
        return (changes.count, changes.reduce(Change(added: 0, removed: 0), +))
    }
}

/// A change in a file that is not on the map: one that is gone, or that is
/// not code.
public struct Elsewhere: Decodable, Sendable {
    public let id: String
    public let change: Change
    public let gone: Bool

    public init(id: String, change: Change, gone: Bool) {
        self.id = id
        self.change = change
        self.gone = gone
    }
}

public struct Part: Decodable, Sendable {
    public let id: String
    public let name: String
    public let lines: Int
    /// Where it is on the map.
    public let frame: Frame
    public let files: [File]

    public init(id: String, name: String, lines: Int, frame: Frame, files: [File]) {
        self.id = id
        self.name = name
        self.lines = lines
        self.frame = frame
        self.files = files
    }
}

public struct File: Decodable, Sendable {
    public let id: String
    public let name: String
    public let lines: Int
    public let about: String?
    public let change: Change?
    /// Where it is in its part, which is 1 by 1.
    public let frame: Frame

    public init(
        id: String, name: String, lines: Int, about: String? = nil, change: Change? = nil,
        frame: Frame
    ) {
        self.id = id
        self.name = name
        self.lines = lines
        self.about = about
        self.change = change
        self.frame = frame
    }
}

public struct Change: Decodable, Sendable, Equatable {
    public let added: Int
    public let removed: Int

    public init(added: Int, removed: Int) {
        self.added = added
        self.removed = removed
    }

    public static func + (a: Change, b: Change) -> Change {
        Change(added: a.added + b.added, removed: a.removed + b.removed)
    }
}

public struct Link: Decodable, Sendable {
    public let from: String
    public let to: String
    public let new: Bool

    public init(from: String, to: String, new: Bool) {
        self.from = from
        self.to = to
        self.new = new
    }
}

/// A rectangle, sent as its left, top, width and height.
public struct Frame: Decodable, Sendable {
    public let rect: CGRect

    public init(_ rect: CGRect) {
        self.rect = rect
    }

    public init(from decoder: Decoder) throws {
        var values = try decoder.unkeyedContainer()
        let x = try values.decode(CGFloat.self)
        let y = try values.decode(CGFloat.self)
        let width = try values.decode(CGFloat.self)
        rect = CGRect(x: x, y: y, width: width, height: try values.decode(CGFloat.self))
    }
}
