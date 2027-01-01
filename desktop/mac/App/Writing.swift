import AppKit
import SwiftUI
import Theme

/// Where the user writes. Return sends, and Shift-Return is a new line. It
/// grows from two lines to twelve before scrolling.
struct WritingField: NSViewRepresentable {
    static var minimumHeight: CGFloat { WritingView.line * 2 }
    let prompt: String
    @Binding var text: String
    /// Goes up when the user is to write here.
    let calls: Int
    let send: () -> Void
    /// Gives the keyboard back.
    var leave: () -> Void = {}
    /// Told of the arrows, down or up, while nothing is written.
    var step: ((Int) -> Void)?
    @Environment(\.theme) private var theme

    final class Seen { var calls = 0 }

    func makeCoordinator() -> Seen { Seen() }

    func makeNSView(context: Context) -> NSScrollView {
        let view = WritingView(usingTextLayoutManager: false)
        view.setUp()
        return PassingScroll(around: view)
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let view = scroll.documentView as? WritingView else { return }
        let text = $text
        view.changed = { if text.wrappedValue != $0 { text.wrappedValue = $0 } }
        (view.send, view.leave, view.step) = (send, leave, step)
        view.prompt = prompt
        view.show(self.text, theme)
        if context.coordinator.calls != calls {
            context.coordinator.calls = calls
            view.call()
        }
    }

    func sizeThatFits(_ size: ProposedViewSize, nsView: NSScrollView, context: Context) -> CGSize? {
        guard let width = size.width, width.isFinite, width > 0,
            let view = nsView.documentView as? WritingView
        else { return nil }
        let line = WritingView.line
        let height = min(max(view.height(in: width), Self.minimumHeight), line * 12)
        return CGSize(width: width, height: height.rounded(.up))
    }
}

final class WritingView: NSTextView, NSTextViewDelegate {
    var changed: ((String) -> Void)?
    var send: () -> Void = {}
    var leave: () -> Void = {}
    var step: ((Int) -> Void)?
    var prompt = "" { didSet { if prompt != oldValue { needsDisplay = true } } }

    private var theme: Theme?
    /// Whether the user is to write here once this is in a window.
    private var called = false
    private static let letters = NSFont.systemFont(ofSize: 15)
    private static let space: CGFloat = 3
    static let line = NSLayoutManager().defaultLineHeight(for: letters) + space

    func setUp() {
        takePlainText()
        textContainerInset = .zero
        textContainer?.lineFragmentPadding = 0
        delegate = self
        setAccessibilityLabel("Request")
    }

    func show(_ text: String, _ theme: Theme) {
        guard text != string || theme != self.theme else { return }
        self.theme = theme
        if text != string {
            string = text
            undoManager?.removeAllActions(withTarget: self)
            textStorage.map { undoManager?.removeAllActions(withTarget: $0) }
            goToEnd()
        }
        let style = style
        textStorage?.setAttributes(style, range: NSRange(location: 0, length: textStorage?.length ?? 0))
        typingAttributes = style
        insertionPointColor = theme.color(.selected)
        needsDisplay = true
    }

    private var style: [NSAttributedString.Key: Any] {
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineSpacing = Self.space
        return [
            .font: Self.letters, .paragraphStyle: paragraph,
            .foregroundColor: (theme ?? .system).color(.text),
        ]
    }

    func height(in width: CGFloat) -> CGFloat {
        NSAttributedString(string: string, attributes: style).height(in: width)
    }

    func textDidChange(_ notification: Notification) { changed?(string) }

    override func menu(for event: NSEvent) -> NSMenu? {
        // The system's own has the spellings of a word that is wrong.
        selectedRange().length == 0
            ? super.menu(for: event)
            : selectionMenu(for: event, asking: false)
    }

    // MARK: Keys

    override func doCommand(by selector: Selector) {
        switch selector {
        case #selector(insertNewline(_:)):
            if NSApp.currentEvent?.modifierFlags.contains(.shift) == true {
                insertNewlineIgnoringFieldEditor(nil)
            } else {
                send()
            }
        case #selector(cancelOperation(_:)), #selector(complete(_:)): leave()
        case #selector(moveUp(_:)) where string.isEmpty && step != nil: step?(-1)
        case #selector(moveDown(_:)) where string.isEmpty && step != nil: step?(1)
        case #selector(insertTab(_:)): window?.selectNextKeyView(nil)
        case #selector(insertBacktab(_:)): window?.selectPreviousKeyView(nil)
        default: super.doCommand(by: selector)
        }
    }

    // MARK: Being called

    /// Has the user write here, after what is written already, now or once
    /// this is in a window.
    func call() {
        guard let window else {
            called = true
            return
        }
        called = false
        guard !isHiddenOrHasHiddenAncestor, window.firstResponder !== self else { return }
        window.makeFirstResponder(self)
        goToEnd()
    }

    private func goToEnd() {
        setSelectedRange(NSRange(location: (string as NSString).length, length: 0))
        scrollRangeToVisible(selectedRange())
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if called, window != nil { call() }
    }

    override func draw(_ dirty: NSRect) {
        super.draw(dirty)
        guard string.isEmpty, !hasMarkedText() else { return }
        prompt.draw(
            in: bounds,
            withAttributes: [
                .font: Self.letters,
                .foregroundColor: (theme ?? .system).color(.quiet).withAlphaComponent(0.8),
            ])
    }
}
