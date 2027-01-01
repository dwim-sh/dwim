import AppKit

/// Text on the map. It keeps its size while the map is zoomed, so each is
/// drawn once, and then only moved.
@MainActor
public final class Labels {
    public enum Style: CaseIterable {
        case title, smallTitle, file, detail

        var font: NSFont {
            switch self {
            case .title: .systemFont(ofSize: 13, weight: .semibold)
            case .smallTitle: .systemFont(ofSize: 10, weight: .semibold)
            case .file: .systemFont(ofSize: 11, weight: .medium)
            case .detail: .monospacedDigitSystemFont(ofSize: 10, weight: .regular)
            }
        }
    }

    private struct Key: Hashable {
        let text: String
        let style: Style
        let color: CGColor
    }

    private struct Drawn {
        let image: CGImage
        let size: CGSize
    }

    /// Most labels drawn in one frame. The rest come in the next ones, so
    /// that a zoom that brings hundreds into view does not wait for them.
    private static let most = 24

    private var drawn: [Key: Drawn] = [:]
    private var widths: [Style: [Character: CGFloat]] = [:]
    private var left = most
    /// Whether labels were left for the next frame.
    private(set) var waiting = false
    var pixels: CGFloat = 2 {
        didSet { if pixels != oldValue { drawn = [:] } }
    }

    /// Starts a frame.
    func begin() {
        left = Self.most
        waiting = false
    }

    /// How wide `text` is, closely.
    public func width(_ text: String, _ style: Style) -> CGFloat {
        text.reduce(0) { total, character in
            if let width = widths[style]?[character] { return total + width }
            let width = NSAttributedString(
                string: String(character), attributes: [.font: style.font]
            ).size().width
            widths[style, default: [:]][character] = width
            return total + width
        }
    }

    /// `text`, or as much of its start as is not wider than `room`; `nil`
    /// if that is next to nothing.
    public func cut(_ text: String, _ style: Style, to room: CGFloat) -> String? {
        if width(text, style) <= room { return text }
        var left = room - width("…", style)
        var kept = ""
        for character in text {
            left -= width(String(character), style)
            if left < 0 { break }
            kept.append(character)
        }
        return kept.count < 3 ? nil : kept + "…"
    }

    /// What a file called `name` is called where there is `room`: its path in
    /// its part, or as much as there is room for of what tells it from others.
    public func file(_ name: String, in room: CGFloat) -> String? {
        width(name, .file) <= room ? name : cut(Self.short(name), .file, to: room)
    }

    /// The own name of the file at `path`, after its folder's where many files
    /// have that name.
    public static func short(_ path: String) -> String {
        let common: Set = ["mod", "lib", "main", "index", "__init__", "page", "layout", "route"]
        let names = path.split(separator: "/")
        let own = names.last ?? ""
        let isCommon = common.contains(String(own.prefix { $0 != "." }))
        return names.suffix(isCommon ? 2 : 1).joined(separator: "/")
    }

    /// Puts `text` in `layer` with its top left at `point`. The layer is
    /// hidden while the text waits to be drawn.
    public func put(
        _ text: String, _ style: Style, _ color: CGColor, in layer: CALayer, at point: CGPoint
    ) {
        let key = Key(text: text, style: style, color: color)
        guard let drawn = drawn[key] ?? draw(key) else {
            waiting = true
            layer.isHidden = true
            return
        }
        if layer.contents as! CGImage? !== drawn.image {
            layer.contents = drawn.image
            layer.contentsScale = pixels
            layer.anchorPoint = .zero
            layer.bounds = CGRect(origin: .zero, size: drawn.size)
        }
        // On whole pixels, or the text blurs.
        layer.position = CGPoint(
            x: (point.x * pixels).rounded() / pixels, y: (point.y * pixels).rounded() / pixels)
        layer.isHidden = false
    }

    private func draw(_ key: Key) -> Drawn? {
        guard left > 0 else { return nil }
        left -= 1
        let line = CTLineCreateWithAttributedString(
            NSAttributedString(
                string: key.text,
                attributes: [
                    .font: key.style.font,
                    NSAttributedString.Key(kCTForegroundColorAttributeName as String): key.color,
                ]))
        var (ascent, descent) = (CGFloat(0), CGFloat(0))
        let width = CTLineGetTypographicBounds(line, &ascent, &descent, nil)
        let size = CGSize(width: ceil(width) + 1, height: ceil(ascent + descent))
        guard
            let context = CGContext(
                data: nil, width: Int(size.width * pixels), height: Int(size.height * pixels),
                bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }
        context.scaleBy(x: pixels, y: pixels)
        context.textPosition = CGPoint(x: 0, y: descent)
        CTLineDraw(line, context)
        guard let image = context.makeImage() else { return nil }
        let drawn = Drawn(image: image, size: size)
        self.drawn[key] = drawn
        return drawn
    }
}
