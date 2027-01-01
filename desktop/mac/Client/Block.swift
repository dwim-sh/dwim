/// A part of a text that stands on its own lines.
public enum Block: Sendable, Equatable {
    case heading(level: Int, [Span])
    case text([Span])
    /// Of a list, in `depth` other lists, with its number or dot.
    case item(depth: Int, mark: String, [Span])
    case quote([Span])
    case code([[Code.Piece]])
    /// The first row is what the columns are called.
    case table([[[Span]]])
    case rule
}

/// A piece of a line, and how it is written.
public struct Span: Decodable, Sendable, Equatable {
    public enum Style: String, Sendable { case plain, strong, emphasis, code, link }
    public let style: Style
    public let text: String

    public init(from decoder: Decoder) throws {
        var values = try decoder.unkeyedContainer()
        // A style that a newer core knows is only text here.
        style = Style(rawValue: try values.decode(String.self)) ?? .plain
        text = try values.decode(String.self)
    }
}

extension Block: Decodable {
    private enum Key: CodingKey { case type, level, spans, depth, mark, lines, rows }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: Key.self)
        let spans = try values.decodeIfPresent([Span].self, forKey: .spans) ?? []
        self =
            switch try values.decode(String.self, forKey: .type) {
            case "heading": .heading(level: try values.decode(Int.self, forKey: .level), spans)
            case "item":
                .item(
                    depth: try values.decode(Int.self, forKey: .depth),
                    mark: try values.decode(String.self, forKey: .mark), spans)
            case "quote": .quote(spans)
            case "code": .code(try values.decode([[Code.Piece]].self, forKey: .lines))
            case "table": .table(try values.decode([[[Span]]].self, forKey: .rows))
            case "rule": .rule
            // One that a newer core knows is only text here.
            default: .text(spans)
            }
    }
}
