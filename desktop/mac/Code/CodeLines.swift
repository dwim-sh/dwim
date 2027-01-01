import AppKit
import Client
import Theme

/// The lines of a file. Only the ones that are seen are drawn, so a file
/// of any length opens at once. Whole lines are selected, by a click or a
/// drag over them.
@MainActor
final class CodeLines: NSView {
    private var lines: [Code.Line] = []
    private var theme = Theme.system
    private var gutter: CGFloat = 40
    private var selected: ClosedRange<Int>? {
        didSet {
            guard selected != oldValue else { return }
            needsDisplay = true
            onSelect?(numbers(of: selected))
        }
    }
    private var anchor = 0
    /// The change that was gone to last.
    private var visited: Int?

    /// Told the numbers of the lines that are selected.
    var onSelect: ((ClosedRange<Int>?) -> Void)?
    /// Told that the user wants to ask about them.
    var onAsk: (() -> Void)?
    /// The path of the file.
    var name: () -> String = { "" }

    private static let height: CGFloat = 18
    private static let font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
    private static let small = NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular)
    private static let advance = ("0" as NSString).size(withAttributes: [.font: font]).width

    var isEmpty: Bool { lines.isEmpty }
    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }

    func show(_ lines: [Code.Line], _ theme: Theme) {
        // A file that is read again and is the same keeps its selection.
        let same = lines == self.lines
        self.lines = lines
        self.theme = theme
        if !same {
            selected = nil
            visited = nil
        }
        let digits = String(lines.count).count
        gutter = CGFloat(max(digits, 3)) * 7 + 34
        resize()
        needsDisplay = true
    }

    func use(_ theme: Theme) {
        self.theme = theme
        needsDisplay = true
    }

    private func resize() {
        let longest = lines.reduce(0) { max($0, $1.length) }
        let room = enclosingScrollView?.contentSize ?? .zero
        setFrameSize(
            CGSize(
                width: max(gutter + CGFloat(longest) * Self.advance + 16, room.width),
                height: CGFloat(lines.count) * Self.height + 10))
    }

    override func viewDidMoveToSuperview() {
        super.viewDidMoveToSuperview()
        guard let clip = superview else { return }
        clip.postsFrameChangedNotifications = true
        NotificationCenter.default.addObserver(
            self, selector: #selector(clipResized), name: NSView.frameDidChangeNotification,
            object: clip)
    }

    @objc private func clipResized() { resize() }

    // MARK: Drawing

    override func draw(_ dirty: NSRect) {
        guard !lines.isEmpty else { return }
        let first = max(Int(dirty.minY / Self.height), 0)
        let last = min(Int(dirty.maxY / Self.height), lines.count - 1)
        guard first <= last else { return }
        let quiet: [NSAttributedString.Key: Any] = [
            .font: Self.small, .foregroundColor: theme.color(.quiet).withAlphaComponent(0.7),
        ]
        for at in first...last {
            let line = lines[at]
            let row = CGRect(
                x: 0, y: CGFloat(at) * Self.height, width: bounds.width, height: Self.height)
            if let role = line.mark.role {
                theme.color(role).withAlphaComponent(0.16).setFill()
                row.fill(using: .sourceOver)
                // Told by more than its colour.
                (line.mark == .added ? "+" : "−").draw(
                    at: CGPoint(x: gutter - 16, y: row.minY + 1),
                    withAttributes: [.font: Self.font, .foregroundColor: theme.color(role)])
            }
            if let selected, selected.contains(at) {
                theme.color(.selected).withAlphaComponent(0.22).setFill()
                row.fill(using: .sourceOver)
            }
            if let number = line.number {
                let text = "\(number)" as NSString
                let width = text.size(withAttributes: quiet).width
                text.draw(
                    at: CGPoint(x: gutter - 24 - width, y: row.minY + 3), withAttributes: quiet)
            }
            words(of: line).draw(at: CGPoint(x: gutter, y: row.minY + 1))
        }
    }

    private func words(of line: Code.Line) -> NSAttributedString {
        let words = NSMutableAttributedString()
        for piece in line.pieces {
            words.append(
                NSAttributedString(
                    string: piece.text.replacingOccurrences(of: "\t", with: "    "),
                    attributes: [
                        .font: Self.font, .foregroundColor: theme.color(piece.kind.role),
                    ]))
        }
        return words
    }

    // MARK: Changes

    /// Scrolls to the first line of the next change, if `forward`, or of
    /// the one before; to the first of all with nothing.
    func goToChange(after forward: Bool?) {
        let starts = lines.indices.filter { at in
            lines[at].mark != .same && (at == 0 || lines[at - 1].mark == .same)
        }
        let next: Int? =
            switch (forward, visited) {
            case (true?, let last?): starts.first { $0 > last } ?? starts.first
            case (false?, let last?): starts.last { $0 < last } ?? starts.last
            default: starts.first
            }
        guard let next, let clip = superview as? NSClipView else { return }
        visited = next
        let seen = clip.bounds.height - clip.contentInsets.bottom
        let most = max(frame.height - seen, 0)
        let y = min(max(CGFloat(next) * Self.height - seen / 4, 0), most)
        clip.setBoundsOrigin(CGPoint(x: 0, y: y))
        enclosingScrollView?.reflectScrolledClipView(clip)
    }

    // MARK: Selecting

    private func line(at event: NSEvent) -> Int {
        let y = convert(event.locationInWindow, from: nil).y
        return min(max(Int(y / Self.height), 0), max(lines.count - 1, 0))
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        guard !lines.isEmpty else { return }
        let at = line(at: event)
        if event.modifierFlags.contains(.shift), selected != nil {
            selected = min(anchor, at)...max(anchor, at)
        } else if selected == at...at {
            selected = nil
        } else {
            anchor = at
            selected = at...at
        }
    }

    override func mouseDragged(with event: NSEvent) {
        guard !lines.isEmpty, selected != nil else { return }
        autoscroll(with: event)
        let at = line(at: event)
        selected = min(anchor, at)...max(anchor, at)
    }

    override func mouseUp(with event: NSEvent) {}

    @objc func copy(_ sender: Any?) {
        guard let selected else { return NSSound.beep() }
        let text = lines[selected].map { $0.pieces.map(\.text).joined() }.joined(separator: "\n")
        putOnPasteboard(text + "\n")
    }

    /// What can be done with the lines that are selected, or with the one
    /// that is clicked.
    override func menu(for event: NSEvent) -> NSMenu? {
        guard !lines.isEmpty else { return nil }
        window?.makeFirstResponder(self)
        let at = line(at: event)
        if selected?.contains(at) != true {
            anchor = at
            selected = at...at
        }
        let menu = NSMenu()
        menu.allowsContextMenuPlugIns = false
        menu.addItem(withTitle: "Copy", action: #selector(copy(_:)), keyEquivalent: "c")
        // A line that was removed is nowhere to be asked about.
        if numbers(of: selected) != nil {
            let one = selected?.count == 1
            let ask = menu.addItem(
                withTitle: one ? "Ask About This Line" : "Ask About These Lines",
                action: #selector(ask(_:)), keyEquivalent: "")
            ask.image = NSImage(systemSymbolName: "text.bubble", accessibilityDescription: nil)
            menu.addItem(.separator())
            menu.addItem(
                withTitle: "Copy Location", action: #selector(copyLocation(_:)), keyEquivalent: "")
        }
        menu.items.forEach { $0.target = self }
        return menu
    }

    @objc private func ask(_ sender: Any?) { onAsk?() }

    /// Copies where the lines are, as `path:12-14`.
    @objc private func copyLocation(_ sender: Any?) {
        guard let numbers = numbers(of: selected) else { return }
        let end = numbers.count == 1 ? "" : "-\(numbers.upperBound)"
        putOnPasteboard("\(name()):\(numbers.lowerBound)\(end)")
    }

    private func putOnPasteboard(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    override func selectAll(_ sender: Any?) {
        if !lines.isEmpty { selected = 0...lines.count - 1 }
    }

    /// The numbers of the lines in `range` that are in the file now.
    private func numbers(of range: ClosedRange<Int>?) -> ClosedRange<Int>? {
        guard let range else { return nil }
        let numbers = lines[range].compactMap(\.number)
        guard let first = numbers.first, let last = numbers.last else { return nil }
        return first...last
    }

    // MARK: Said aloud

    override func isAccessibilityElement() -> Bool { true }
    override func accessibilityRole() -> NSAccessibility.Role? { .staticText }
    override func accessibilityLabel() -> String? { "Code" }
    override func accessibilityValue() -> Any? {
        lines.map { line in
            let said = line.mark == .same ? "" : line.mark == .added ? "added: " : "removed: "
            return said + line.pieces.map(\.text).joined()
        }.joined(separator: "\n")
    }
}

extension Code.Mark {
    fileprivate var role: Theme.Role? {
        switch self {
        case .same: nil
        case .added: .added
        case .removed: .removed
        }
    }
}

extension Code.Kind {
    /// The colour it has.
    public var role: Theme.Role {
        switch self {
        case .text: .text
        case .comment: .comment
        case .string: .string
        case .keyword: .keyword
        case .number: .number
        }
    }
}
