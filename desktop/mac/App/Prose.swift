import AppKit
import Client
import Code
import SwiftUI
import Theme

/// What the agent writes, in the colours of the theme. All of it can be
/// selected at once, as in a document.
struct Prose: NSViewRepresentable {
    enum Content: Equatable {
        case blocks([Block])
        /// A sentence of the agent, with its code told from its words.
        case line(String)
        /// What the user wrote, as it was written.
        case asked(String)
    }

    let content: Content
    /// The most lines that are shown, if not all are.
    var most = 0
    @Environment(\.theme) private var theme

    final class Seen {
        var content: Content?
        var theme: Theme?
    }

    func makeCoordinator() -> Seen { Seen() }

    func makeNSView(context: Context) -> NSScrollView {
        let text = ReadingView(usingTextLayoutManager: false)
        text.isEditable = false
        text.textContainerInset = .zero
        text.textContainer?.lineFragmentPadding = 0
        text.textContainer?.show(most: most)
        text.linkTextAttributes = [:]
        return PassingScroll(around: text)
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        let seen = context.coordinator
        guard let text = scroll.documentView as? NSTextView,
            seen.content != content || seen.theme != theme
        else { return }
        (seen.content, seen.theme) = (content, theme)
        text.textStorage?.setAttributedString(Letters(theme).write(content))
        text.selectedTextAttributes = [
            .backgroundColor: theme.color(.selected).withAlphaComponent(0.3)
        ]
    }

    func sizeThatFits(_ size: ProposedViewSize, nsView: NSScrollView, context: Context) -> CGSize? {
        guard let width = size.width, width.isFinite, width > 0 else { return nil }
        let height = Letters(theme).write(content).height(in: width, most: most).rounded(.up) + 1
        return CGSize(width: width, height: min(height, size.height ?? height))
    }

    /// A single sentence, whose code is told from its words.
    static func line(_ text: String, _ theme: Theme) -> AttributedString {
        let options = AttributedString.MarkdownParsingOptions(
            interpretedSyntax: .inlineOnlyPreservingWhitespace)
        let whole = text.trimmingCharacters(in: .whitespacesAndNewlines)
        var line =
            (try? AttributedString(markdown: whole, options: options)) ?? AttributedString(whole)
        for run in line.runs where run.inlinePresentationIntent?.contains(.code) == true {
            line[run.range].foregroundColor = theme.tint(.string)
        }
        return line
    }
}

/// Writes blocks in the letters, colours and spaces they have on screen.
@MainActor
private struct Letters {
    private let theme: Theme
    private static let size: CGFloat = 14.5
    private static let plain = NSFont.systemFont(ofSize: size)
    private static let strong = NSFont.systemFont(ofSize: size, weight: .semibold)
    private static let slanted = NSFontManager.shared.convert(plain, toHaveTrait: .italicFontMask)
    private static let code = NSFont.monospacedSystemFont(ofSize: 12.5, weight: .regular)

    init(_ theme: Theme) { self.theme = theme }

    func write(_ content: Prose.Content) -> NSAttributedString {
        switch content {
        case .blocks(let blocks): return write(blocks)
        case .asked(let text): return NSAttributedString(string: text, attributes: style(Self.strong, .text))
        case .line(let text):
            let line = NSMutableAttributedString()
            let written = Prose.line(text, theme)
            for run in written.runs {
                let intent = run.inlinePresentationIntent ?? []
                let code = intent.contains(.code)
                let font =
                    code
                    ? NSFont.monospacedSystemFont(ofSize: Self.size - 1.5, weight: .regular)
                    : intent.contains(.stronglyEmphasized)
                        ? Self.strong
                        : intent.contains(.emphasized) ? Self.slanted : Self.plain
                line.append(
                    NSAttributedString(
                        string: String(written[run.range].characters),
                        attributes: style(font, code ? .string : .text)))
            }
            return line
        }
    }

    private func style(_ font: NSFont, _ color: Theme.Role) -> [NSAttributedString.Key: Any] {
        [.font: font, .foregroundColor: theme.color(color), .paragraphStyle: Self.paragraph()]
    }

    private func write(_ blocks: [Block]) -> NSAttributedString {
        let all = NSMutableAttributedString()
        for (at, block) in blocks.enumerated() {
            let style = Self.paragraph()
            if at == 0 { style.paragraphSpacingBefore = 0 }
            switch block {
            case .heading(let level, let spans):
                let font = NSFont.systemFont(
                    ofSize: [17, 16, 15][min(level, 3) - 1], weight: .semibold)
                if at > 0 { style.paragraphSpacingBefore = 12 }
                style.paragraphSpacing = 6
                all.append(line(spans, style, font: font, color: .keyword))
            case .text(let spans):
                all.append(line(spans, style))
            case .item(let depth, let mark, let spans):
                let indent = CGFloat(depth) * 22
                style.tabStops = [NSTextTab(textAlignment: .left, location: indent + 22)]
                style.firstLineHeadIndent = indent
                style.headIndent = indent + 22
                // The end of a list is as far from what follows as a paragraph.
                if at + 1 < blocks.count, case .item = blocks[at + 1] { style.paragraphSpacing = 6 }
                let start = NSMutableAttributedString(
                    string: mark + "\t",
                    attributes: [
                        .font: Self.plain, .foregroundColor: theme.color(.keyword),
                        .paragraphStyle: style,
                    ])
                start.append(line(spans, style))
                all.append(start)
            case .quote(let spans):
                let bar = Self.box()
                bar.setWidth(3, type: .absoluteValueType, for: .border, edge: .minX)
                bar.setBorderColor(theme.color(.link))
                bar.setWidth(12, type: .absoluteValueType, for: .padding, edge: .minX)
                bar.setWidth(10, type: .absoluteValueType, for: .margin, edge: .maxY)
                style.textBlocks = [bar]
                style.paragraphSpacing = 0
                all.append(line(spans, style, color: .quiet))
            case .code(let lines):
                all.append(code(lines))
            case .table(let rows):
                all.append(table(rows))
            case .rule:
                let bar = Self.box()
                bar.setWidth(1, type: .absoluteValueType, for: .border, edge: .maxY)
                bar.setBorderColor(theme.color(.link).withAlphaComponent(0.5))
                bar.setWidth(14, type: .absoluteValueType, for: .margin, edge: .maxY)
                style.textBlocks = [bar]
                style.maximumLineHeight = 4
                all.append(line([], style))
            }
        }
        // The end of the last line would be an empty one under it.
        switch blocks.last {
        case .text, .item, .heading:
            all.deleteCharacters(in: NSRange(location: all.length - 1, length: 1))
        default: break
        }
        return all
    }

    private static func paragraph() -> NSMutableParagraphStyle {
        let style = NSMutableParagraphStyle()
        style.lineSpacing = 4
        style.paragraphSpacing = 12
        return style
    }

    /// What has a colour or a border of its own around some lines: a table
    /// of one cell, as a block that is in no table is not drawn.
    private static func box() -> NSTextTableBlock {
        let table = NSTextTable()
        table.numberOfColumns = 1
        let cell = NSTextTableBlock(
            table: table, startingRow: 0, rowSpan: 1, startingColumn: 0, columnSpan: 1)
        cell.setContentWidth(100, type: .percentageValueType)
        return cell
    }

    /// Spans, and the end of the line.
    private func line(
        _ spans: [Span], _ style: NSParagraphStyle, font: NSFont = plain, color: Theme.Role = .text
    ) -> NSAttributedString {
        let line = NSMutableAttributedString()
        for span in spans {
            let (font, color): (NSFont, Theme.Role) =
                switch span.style {
                case .plain: (font, color)
                case .strong: (font === Self.plain ? Self.strong : font, color)
                case .emphasis: (font === Self.plain ? Self.slanted : font, color)
                case .code:
                    (.monospacedSystemFont(ofSize: font.pointSize - 1.5, weight: .regular), .string)
                case .link: (font, .selected)
                }
            line.append(
                NSAttributedString(
                    string: span.text, attributes: [.font: font, .foregroundColor: theme.color(color)]))
        }
        line.append(NSAttributedString(string: "\n", attributes: [.font: font]))
        line.addAttribute(
            .paragraphStyle, value: style, range: NSRange(location: 0, length: line.length))
        return line
    }

    private func code(_ lines: [[Code.Piece]]) -> NSAttributedString {
        let card = Self.box()
        card.backgroundColor = theme.color(.part)
        card.setWidth(12, type: .absoluteValueType, for: .padding)
        card.setWidth(14, type: .absoluteValueType, for: .margin, edge: .maxY)
        let style = NSMutableParagraphStyle()
        style.textBlocks = [card]
        style.lineSpacing = 3
        let all = NSMutableAttributedString()
        for line in lines.isEmpty ? [[]] : lines {
            for piece in line {
                all.append(
                    NSAttributedString(
                        string: piece.text,
                        attributes: [.foregroundColor: theme.color(piece.kind.role)]))
            }
            all.append(NSAttributedString(string: "\n"))
        }
        all.addAttributes(
            [.font: Self.code, .paragraphStyle: style], range: NSRange(location: 0, length: all.length))
        return all
    }

    private func table(_ rows: [[[Span]]]) -> NSAttributedString {
        let table = NSTextTable()
        table.numberOfColumns = rows.map(\.count).max() ?? 1
        table.collapsesBorders = true
        // Each column has room by how much is in it.
        let lengths = (0..<table.numberOfColumns).map { x in
            let most = rows.map { x < $0.count ? $0[x].reduce(0) { $0 + $1.text.count } : 0 }.max()
            return CGFloat(min(max(most ?? 0, 6), 60) + 3)
        }
        let whole = lengths.reduce(0, +)
        let all = NSMutableAttributedString()
        for (y, row) in rows.enumerated() {
            for x in 0..<table.numberOfColumns {
                let cell = NSTextTableBlock(
                    table: table, startingRow: y, rowSpan: 1, startingColumn: x, columnSpan: 1)
                cell.setContentWidth(100 * lengths[x] / whole, type: .percentageValueType)
                cell.setWidth(7, type: .absoluteValueType, for: .padding)
                cell.setWidth(1, type: .absoluteValueType, for: .border, edge: .maxY)
                cell.setBorderColor(theme.color(.link).withAlphaComponent(0.4))
                let style = Self.paragraph()
                style.paragraphSpacing = 0
                style.textBlocks = [cell]
                all.append(
                    line(
                        x < row.count ? row[x] : [], style, font: y == 0 ? Self.strong : Self.plain))
            }
        }
        let after = Self.paragraph()
        after.maximumLineHeight = 6
        all.append(line([], after))
        return all
    }
}
