import AppKit
import Client
import Map
import Theme

/// What is in a file, over its place on the map: its name, how much
/// changed, and its lines.
@MainActor
public final class CodeCard: NSView, FileContent {
    private let title = NSTextField(labelWithString: "")
    private let counts = NSTextField(labelWithString: "")
    private let steps = NSSegmentedControl()
    private let scroll = CodeScroll()
    private let lines = CodeLines()
    private var theme = Theme.system
    private var file: String?
    /// Whether the first change is still to be gone to, once there is room
    /// to show it in.
    private var arriving = false
    private static let header: CGFloat = 36

    public var covered: CGFloat = 0 {
        didSet {
            guard covered != oldValue else { return }
            scroll.contentInsets.bottom = covered
            scroll.scrollerInsets.bottom = 0
            needsLayout = true
        }
    }

    /// Asks for what is in a file, which is to be given to `show(_:)`.
    public var onNeed: ((String) -> Void)?
    /// Told which lines are selected, by their numbers, and of which file.
    public var onSelect: ((String, ClosedRange<Int>?) -> Void)?

    /// Told that the user wants to ask about the lines that are selected.
    public var onAsk: (() -> Void)?

    /// Told whether a file is shown.
    public var onOpen: ((Bool) -> Void)?

    public init() {
        super.init(frame: .zero)
        wantsLayer = true
        layer?.cornerRadius = 9
        layer?.cornerCurve = .continuous
        layer?.masksToBounds = true
        layer?.borderWidth = 1
        title.font = .systemFont(ofSize: 13, weight: .semibold)
        title.lineBreakMode = .byTruncatingHead
        title.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        counts.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        steps.segmentCount = 2
        steps.trackingMode = .momentary
        steps.segmentStyle = .rounded
        steps.controlSize = .small
        for (at, name, words) in [
            (0, "chevron.up", "Previous change"), (1, "chevron.down", "Next change"),
        ] {
            steps.setImage(
                NSImage(systemSymbolName: name, accessibilityDescription: words), forSegment: at)
            steps.setToolTip(words, forSegment: at)
        }
        steps.target = self
        steps.action = #selector(step(_:))
        scroll.documentView = lines
        scroll.hasVerticalScroller = true
        scroll.hasHorizontalScroller = true
        scroll.autohidesScrollers = true
        scroll.drawsBackground = false
        scroll.automaticallyAdjustsContentInsets = false
        for view in [title, counts, steps, scroll] {
            view.translatesAutoresizingMaskIntoConstraints = false
            addSubview(view)
        }
        NSLayoutConstraint.activate([
            title.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 14),
            title.centerYAnchor.constraint(equalTo: topAnchor, constant: Self.header / 2),
            counts.leadingAnchor.constraint(equalTo: title.trailingAnchor, constant: 10),
            counts.firstBaselineAnchor.constraint(equalTo: title.firstBaselineAnchor),
            steps.leadingAnchor.constraint(
                greaterThanOrEqualTo: counts.trailingAnchor, constant: 10),
            steps.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -10),
            steps.centerYAnchor.constraint(equalTo: title.centerYAnchor),
            scroll.topAnchor.constraint(equalTo: topAnchor, constant: Self.header),
            scroll.leadingAnchor.constraint(equalTo: leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: trailingAnchor),
            scroll.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])
        lines.onSelect = { [weak self] range in
            guard let self, let file else { return }
            onSelect?(file, range)
        }
        lines.onAsk = { [weak self] in self?.onAsk?() }
        lines.name = { [weak self] in self?.file ?? "" }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("a card is made in code")
    }

    public override var isFlipped: Bool { true }

    public func warm() {
        title.stringValue = "a"
        lines.show(Code.Line.sample, theme)
        layoutSubtreeIfNeeded()
        display()
        CATransaction.flush()
        lines.show([], theme)
    }

    /// Shows the file at `path`, once what is in it is known. The one that
    /// is shown already is read again, and stays where it was scrolled to.
    public func open(_ path: String) {
        if path != file {
            file = path
            title.stringValue = path
            counts.stringValue = ""
            steps.isHidden = true
            lines.show([], theme)
            arriving = true
            onOpen?(true)
        }
        onNeed?(path)
    }

    /// Shows what is in the file, if it still is the one to show.
    public func show(_ code: Code) {
        guard code.path == file else { return }
        lines.show(code.lines, theme)
        let added = code.lines.count { $0.mark == .added }
        let removed = code.lines.count { $0.mark == .removed }
        let words = NSMutableAttributedString()
        let put = { (text: String, role: Theme.Role) in
            words.append(
                NSAttributedString(
                    string: text, attributes: [.foregroundColor: self.theme.color(role)]))
        }
        if added > 0 { put("+\(added) ", .added) }
        if removed > 0 { put("−\(removed) ", .removed) }
        if code.cut { put("Only the first \(code.lines.count.formatted()) lines", .quiet) }
        counts.attributedStringValue = words
        steps.isHidden = added + removed == 0
        needsLayout = true
    }

    public override func layout() {
        super.layout()
        guard arriving, !isHidden, !lines.isEmpty else { return }
        arriving = false
        lines.scroll(.zero)
        lines.goToChange(after: nil)
    }

    public override func viewDidUnhide() {
        super.viewDidUnhide()
        needsLayout = true
    }

    public func use(_ theme: Theme) {
        self.theme = theme
        paint()
        if let file { onNeed?(file) }
    }

    public func close() {
        guard file != nil else { return }
        file = nil
        lines.show([], theme)
        onSelect?("", nil)
        onOpen?(false)
    }

    public override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        paint()
    }

    private func paint() {
        effectiveAppearance.performAsCurrentDrawingAppearance {
            layer?.backgroundColor = theme.color(.part).cgColor
            layer?.borderColor = theme.color(.link).cgColor
        }
        title.textColor = theme.color(.text)
        lines.use(theme)
    }

    @objc private func step(_ sender: NSSegmentedControl) {
        goToChange(forward: sender.selectedSegment == 1)
    }

    /// Scrolls to the next change, or to the one before.
    public func goToChange(forward: Bool) {
        lines.goToChange(after: forward)
    }

    public override func magnify(with event: NSEvent) { superview?.magnify(with: event) }
    // A click beside the lines is not one on the map.
    public override func mouseDown(with event: NSEvent) {}
    public override func mouseUp(with event: NSEvent) {}
    public override func mouseDragged(with event: NSEvent) {}
}

/// Scrolls the lines, and leaves zooming to the map.
private final class CodeScroll: NSScrollView {
    override func scrollWheel(with event: NSEvent) {
        if event.modifierFlags.contains(.command) {
            superview?.superview?.scrollWheel(with: event)
        } else {
            super.scrollWheel(with: event)
        }
    }

    override func magnify(with event: NSEvent) { superview?.magnify(with: event) }
}
