/// What is in a file, a line at a time, with what changed in it.
public struct Code: Decodable, Sendable {
    public enum Mark: String, Decodable, Sendable { case same, added, removed }
    public enum Kind: String, Sendable { case text, comment, string, keyword, number }

    /// Some text of one kind.
    public struct Piece: Decodable, Sendable, Equatable {
        public let kind: Kind
        public let text: String

        public init(from decoder: Decoder) throws {
            var values = try decoder.unkeyedContainer()
            // A kind that a newer core knows is only text here.
            kind = Kind(rawValue: try values.decode(String.self)) ?? .text
            text = try values.decode(String.self)
        }

        init(_ kind: Kind, _ text: String) {
            self.kind = kind
            self.text = text
        }
    }

    public struct Line: Decodable, Sendable, Equatable {
        /// Its number in the file as it is now, unless it was removed.
        public let number: Int?
        public let mark: Mark
        public let pieces: [Piece]

        /// More lines than fit, wider than fits, of each mark and kind.
        public static let sample: [Line] = (1...200).map { number in
            let marks: [Mark] = [.same, .added, .removed]
            let kinds: [Kind] = [.text, .comment, .string, .keyword, .number]
            let text = String(repeating: "a1 ", count: 80)
            return Line(
                number: number, mark: marks[number % 3], pieces: kinds.map { Piece($0, text) })
        }

        /// How many characters it has, a tab being four.
        public var length: Int {
            pieces.reduce(0) { total, piece in
                piece.text.utf8.reduce(total + piece.text.count) { $1 == 9 ? $0 + 3 : $0 }
            }
        }
    }

    public let path: String
    public let lines: [Line]
    /// Whether the file is longer than what is here.
    public let cut: Bool
}
