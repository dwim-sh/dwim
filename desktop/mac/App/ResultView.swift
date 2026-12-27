import AppKit
import Client
import SwiftUI
import Theme

/// What a program prints, which the user changes into what it should
/// print. Then it shows which lines have come true.
struct ResultView: View {
    let work: Work
    let works: Works
    @Environment(\.theme) private var theme

    var body: some View {
        if let result = work.result {
            Surface(
                lines: lines(of: result), editable: work.canEdit, theme: theme,
                edit: { work.edited = $0 }, done: works.want
            )
            .background(Color(nsColor: theme.color(.part)))
            .clipShape(shape)
            .overlay(shape.strokeBorder(border(of: result), lineWidth: work.isEdited ? 2 : 1))
            .opacity(result.running && result.rows.isEmpty ? 0.5 : 1)
        }
    }

    private var shape: some InsettableShape {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
    }

    private func border(of result: Client.Result) -> Color {
        Color(nsColor: theme.color(work.isEdited ? .selected : .link))
            .opacity(work.isEdited ? 1 : 0.5)
    }

    private func lines(of result: Client.Result) -> [Surface.Line] {
        guard work.canEdit else {
            return result.rows.map { Surface.Line(text: $0.text, mark: $0.state.mark) }
        }
        let printed = result.shown
        guard let edited = work.edited else {
            return printed.map { Surface.Line(text: $0.text, mark: work.again ? nil : $0.state.mark) }
        }
        let new = edited.components(separatedBy: "\n")
        let changes = new.difference(from: printed.map(\.text))
        var written = Set<Int>()
        for case .insert(let at, _, _) in changes { written.insert(at) }
        return new.enumerated().map { at, text in
            Surface.Line(text: text, mark: written.contains(at) ? .written : nil)
        }
    }
}

extension Client.Result.State {
    fileprivate var mark: Surface.Mark? {
        switch self {
        case .same: nil
        case .true: .true
        case .wanted: .wanted
        case .old: .old
        case .new: .new
        case .gone: .gone
        }
    }
}

/// Lines of text that can be typed over, each marked for what it is.
private struct Surface: NSViewRepresentable {
    enum Mark { case written, wanted, `true`, old, new, gone }

    struct Line: Equatable {
        let text: String
        let mark: Mark?
    }

    let lines: [Line]
    let editable: Bool
    let theme: Theme
    let edit: (String) -> Void
    /// The user is done with writing.
    let done: () -> Void

    func makeNSView(context: Context) -> NSScrollView {
        let text = MarkedText(usingTextLayoutManager: false)
        text.isRichText = false
        text.allowsUndo = true
        text.drawsBackground = false
        text.isAutomaticQuoteSubstitutionEnabled = false
        text.isAutomaticDashSubstitutionEnabled = false
        text.isAutomaticTextReplacementEnabled = false
        text.isAutomaticSpellingCorrectionEnabled = false
        text.isContinuousSpellCheckingEnabled = false
        text.textContainerInset = CGSize(width: 34, height: 14)
        text.textContainer?.widthTracksTextView = true
        text.isVerticallyResizable = true
        text.autoresizingMask = .width
        text.delegate = text
        text.setAccessibilityLabel("What it prints")
        let scroll = NSScrollView()
        scroll.documentView = text
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let text = scroll.documentView as? MarkedText else { return }
        text.edit = edit
        text.done = done
        text.isEditable = editable
        text.show(lines, theme)
    }

    /// As tall as its lines, with room for a few more.
    func sizeThatFits(_ size: ProposedViewSize, nsView: NSScrollView, context: Context) -> CGSize? {
        guard let width = size.width, width.isFinite, width > 0,
            let text = nsView.documentView as? NSTextView, let layout = text.layoutManager,
            let container = text.textContainer
        else { return nil }
        layout.ensureLayout(for: container)
        let height = max(layout.usedRect(for: container).height + 28, 90).rounded(.up)
        return CGSize(width: width, height: min(height, size.height ?? height))
    }

    final class MarkedText: NSTextView, NSTextViewDelegate {
        private var lines: [Line] = []
        private var theme = Theme.system
        var edit: ((String) -> Void)?
        var done: (() -> Void)?
        private static let letters = NSFont.monospacedSystemFont(ofSize: 13, weight: .regular)

        func show(_ lines: [Line], _ theme: Theme) {
            guard lines != self.lines || theme != self.theme else { return }
            (self.lines, self.theme) = (lines, theme)
            insertionPointColor = theme.color(.selected)
            selectedTextAttributes = [
                .backgroundColor: theme.color(.selected).withAlphaComponent(0.3)
            ]
            let whole = lines.map(\.text).joined(separator: "\n")
            // What the user just typed is there already.
            if string != whole { string = whole }
            paint()
            needsDisplay = true
        }

        private func paint() {
            guard let textStorage else { return }
            let style = NSMutableParagraphStyle()
            style.lineSpacing = 5
            let plain: [NSAttributedString.Key: Any] = [
                .font: Self.letters, .foregroundColor: theme.color(.text), .paragraphStyle: style,
            ]
            typingAttributes = plain
            textStorage.beginEditing()
            textStorage.setAttributes(plain, range: NSRange(location: 0, length: textStorage.length))
            for (line, range) in zip(lines, ranges()) {
                switch line.mark {
                case .old, .gone:
                    textStorage.addAttributes(
                        [
                            .foregroundColor: theme.color(.quiet),
                            .strikethroughStyle: NSUnderlineStyle.single.rawValue,
                        ], range: range)
                case .wanted:
                    textStorage.addAttribute(
                        .foregroundColor, value: theme.color(.selected), range: range)
                default: break
                }
            }
            textStorage.endEditing()
        }

        /// Where each line is, without its end.
        private func ranges() -> [NSRange] {
            var at = 0
            return lines.map { line in
                let length = (line.text as NSString).length
                defer { at += length + 1 }
                return NSRange(location: at, length: length)
            }
        }

        override func drawBackground(in dirty: NSRect) {
            super.drawBackground(in: dirty)
            guard let layoutManager, let textContainer else { return }
            for (line, range) in zip(lines, ranges()) {
                guard let mark = line.mark else { continue }
                let glyphs = layoutManager.glyphRange(
                    forCharacterRange: range, actualCharacterRange: nil)
                var row =
                    range.length > 0
                    ? layoutManager.boundingRect(forGlyphRange: glyphs, in: textContainer)
                    : range.location < (string as NSString).length
                        ? layoutManager.lineFragmentRect(
                            forGlyphAt: glyphs.location, effectiveRange: nil)
                        : layoutManager.extraLineFragmentRect
                row.origin.y += textContainerOrigin.y - 2
                (row.origin.x, row.size.width) = (0, bounds.width)
                // The last line has no space under it.
                row.size.height = max(
                    row.height, layoutManager.defaultLineHeight(for: Self.letters) + 5)
                guard row.intersects(dirty) else { continue }
                theme.color(mark.role).withAlphaComponent(0.15).setFill()
                row.fill(using: .sourceOver)
                // Told by more than its colour.
                mark.sign.draw(
                    at: CGPoint(x: 13, y: row.minY + 1),
                    withAttributes: [.font: Self.letters, .foregroundColor: theme.color(mark.role)])
            }
        }

        func textDidChange(_ notification: Notification) { edit?(string) }

        override func keyDown(with event: NSEvent) {
            if event.keyCode == 36, event.modifierFlags.contains(.command) { done?() } else {
                super.keyDown(with: event)
            }
        }
    }
}

extension Surface.Mark {
    fileprivate var role: Theme.Role {
        switch self {
        case .written, .wanted: .selected
        case .true: .added
        case .old: .removed
        case .new, .gone: .agent
        }
    }

    fileprivate var sign: String {
        switch self {
        case .written: "›"
        case .wanted: "○"
        case .true: "✓"
        case .old, .gone: "−"
        case .new: "+"
        }
    }
}
