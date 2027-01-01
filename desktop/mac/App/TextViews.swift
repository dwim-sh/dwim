import AppKit

/// Scrolls a text, and leaves scrolling to what it is in when all of the
/// text is seen.
final class PassingScroll: NSScrollView {
    /// Has `text` in it, as wide as there is room and as tall as it needs.
    convenience init(around text: NSTextView) {
        self.init(frame: .zero)
        text.drawsBackground = false
        text.textContainer?.widthTracksTextView = true
        text.isVerticallyResizable = true
        text.autoresizingMask = .width
        documentView = text
        drawsBackground = false
        hasVerticalScroller = true
        autohidesScrollers = true
        verticalScrollElasticity = .none
    }

    override func scrollWheel(with event: NSEvent) {
        if let documentView, documentView.frame.height > contentSize.height + 1 {
            super.scrollWheel(with: event)
        } else {
            nextResponder?.scrollWheel(with: event)
        }
    }
}

extension NSTextView {
    /// Has what is typed stay as it was typed.
    func takePlainText() {
        isRichText = false
        allowsUndo = true
        isAutomaticQuoteSubstitutionEnabled = false
        isAutomaticDashSubstitutionEnabled = false
        isAutomaticTextReplacementEnabled = false
    }
}

extension NSTextContainer {
    /// Shows the first `most` lines, or all of them if that is 0.
    func show(most: Int) {
        maximumNumberOfLines = most
        lineBreakMode = most > 0 ? .byTruncatingTail : .byWordWrapping
    }
}

extension NSAttributedString {
    /// How tall it is in `width`, or its first `most` lines are. It is
    /// measured on its own, for no view to be laid out by it.
    func height(in width: CGFloat, most: Int = 0) -> CGFloat {
        let storage = NSTextStorage(attributedString: self)
        let layout = NSLayoutManager()
        let container = NSTextContainer(size: CGSize(width: width, height: .greatestFiniteMagnitude))
        container.lineFragmentPadding = 0
        container.show(most: most)
        layout.addTextContainer(container)
        storage.addLayoutManager(layout)
        layout.ensureLayout(for: container)
        return layout.usedRect(for: container).height
    }
}
