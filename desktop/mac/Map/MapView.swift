import AppKit
import Client
import Theme

/// The map of a project, which is moved with two fingers or a drag, and
/// zoomed by pinching, or by a double click on a part.
@MainActor
public final class MapView: NSView {
    private let layers: [MapLayer]
    private let labels = Labels()
    public private(set) var project: Project?
    private var theme = Theme.system
    private var link: CADisplayLink?
    private var dirty = false
    private var journey: (from: Camera, to: Camera, start: CFTimeInterval, length: CFTimeInterval)?
    /// Whether the map still shows all of the project, and goes on doing so
    /// when the window changes size.
    public private(set) var fitted = true
    private var pointed: Place?
    private var dragged = false

    /// What shows what is in a file, over the file's place.
    public var content: FileContent? {
        didSet {
            oldValue?.removeFromSuperview()
            guard let content else { return }
            content.isHidden = true
            addSubview(content, positioned: .below, relativeTo: subviews.first)
            content.use(theme)
        }
    }
    /// The file whose content is shown, or will be once it is reached.
    private var entered: String?
    /// A direct jump chooses its destination even when a tiny file cannot
    /// fill the window at maximum zoom, or a folder has just one file.
    private var focused = false
    /// The room at the bottom that something else is over.
    public var covered: CGFloat = 0 {
        didSet { if covered != oldValue { needsLayout = true } }
    }
    /// Space below the window toolbar reserved for navigation.
    public var header: CGFloat = 0 {
        didSet { needsLayout = true }
    }
    /// The room at the bottom that the content of a file stays clear of.
    public var contentCovered: CGFloat = 0 {
        didSet { if contentCovered != oldValue { needsLayout = true } }
    }
    public private(set) var camera = Camera(center: .zero, scale: 1)
    public private(set) var selected: Place? {
        didSet {
            if selected != oldValue {
                onSelect?(selected)
                onNavigate?()
            }
        }
    }
    /// Told when something else is selected.
    public var onSelect: ((Place?) -> Void)?
    public var onNavigate: (() -> Void)?
    /// What uses what in the project.
    public private(set) var links: Links?
    /// Where the user was, to go back to, and came back from.
    private var past: [Stop] = []
    private var future: [Stop] = []
    private struct Stop {
        let selected: String?
        let focused: Bool
        /// None where all of the project was shown.
        let camera: Camera?
    }
    /// Told how long each frame took to prepare, in seconds.
    public var onFrame: ((CFTimeInterval) -> Void)?

    /// A map with `layers` drawn on it, the first at the bottom.
    public init(layers: [MapLayer]) {
        self.layers = layers
        super.init(frame: .zero)
        let root = CALayer()
        root.isGeometryFlipped = true
        root.masksToBounds = true
        layer = root
        wantsLayer = true
        layers.forEach { root.addSublayer($0.world) }
        layers.forEach { root.addSublayer($0.screen) }
        setAccessibilityRole(.group)
        setAccessibilityLabel("Map")
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("a map is made in code")
    }

    public override var isFlipped: Bool { true }
    public override var acceptsFirstResponder: Bool { true }

    /// Shows `project`. The same project stays where it was looked at.
    public func show(_ project: Project) {
        let again = self.project?.name == project.name
        let (wasPointed, wasSelected) = (id(of: pointed), id(of: selected))
        if self.project == nil { warm() }
        self.project = project
        links = Links(project)
        if !again { (past, future) = ([], []) }
        // What was a place in the last map may be another in this one.
        pointed = again ? wasPointed.flatMap(Geometry.places(project)) : nil
        selected = again ? wasSelected.flatMap(Geometry.places(project)) : nil
        if !again {
            journey = nil
            fitted = true
        }
        if selected == nil { focused = false }
        onNavigate?()
        without { layers.forEach { $0.show(project) } }
        paint()
        attend()
        if fitted { camera = whole }
        describe()
        draw()
        // What is in the file may have changed too.
        if let entered { content?.open(entered) }
    }

    /// What the part or file at `place` is called in the project.
    public func id(of place: Place?) -> String? {
        place.flatMap { project?.id(of: $0) }
    }

    /// Has the layers drawn again, after one was told of something new.
    public func refresh() {
        run()
    }

    public func use(_ theme: Theme) {
        self.theme = theme
        content?.use(theme)
        paint()
    }

    // MARK: Moving

    /// The camera that shows all of the project.
    private var whole: Camera {
        guard let project, !project.parts.isEmpty else { return Camera(center: .zero, scale: 1) }
        return camera(showing: Geometry.bounds(of: project), in: room, margin: 28, most: 2)
    }

    /// The camera that shows `rect` in the middle of what the toolbar
    /// leaves, no larger than `most`.
    public func camera(showing rect: CGRect, margin: CGFloat) -> Camera {
        var clear = room
        clear.size.height = max(clear.height - max(contentCovered - covered, 0), 1)
        return camera(showing: rect, in: clear, margin: margin, most: 40)
    }

    private func camera(
        showing rect: CGRect, in room: CGRect, margin: CGFloat, most: CGFloat
    ) -> Camera {
        var camera = Camera(showing: rect, in: room.size, margin: margin)
        camera.scale = min(camera.scale, most)
        camera.center.x -= (room.midX - bounds.midX) / camera.scale
        camera.center.y -= (room.midY - bounds.midY) / camera.scale
        return camera
    }

    /// What nothing is over: the toolbar, the sidebar or the panel.
    private var room: CGRect {
        let insets = safeAreaInsets
        return CGRect(
            x: insets.left, y: insets.top + header,
            width: max(bounds.width - insets.left - insets.right, 1),
            height: max(bounds.height - insets.top - header - covered, 1))
    }

    private var scales: ClosedRange<CGFloat> { whole.scale * 0.5...max(whole.scale * 0.5, 40) }

    /// Shows all of the project.
    @objc public func showAll(_ sender: Any?) {
        guard !fitted || selected != nil else { return }
        leave()
        selected = nil
        pointed = nil
        attend()
        go(to: whole)
        fitted = true
    }

    @objc public func zoomIn(_ sender: Any?) { zoom(by: 1.6) }
    @objc public func zoomOut(_ sender: Any?) { zoom(by: 1 / 1.6) }

    /// Goes to the part or file called `id`.
    public func go(to id: String) {
        guard let place = project.flatMap({ Geometry.places($0)(id) }) else { return }
        leave()
        selected = place
        attend()
        go(to: place)
    }

    /// Marks the part or file called `id` as if it was pointed at.
    public func point(at id: String?) {
        pointed = id.flatMap { id in project.flatMap { Geometry.places($0)(id) } }
        attend()
    }

    public var canGoBack: Bool { !past.isEmpty }
    public var canGoForward: Bool { !future.isEmpty }

    /// Goes to where the user was before, as it was left.
    public func goBack() {
        guard let stop = past.popLast() else { return }
        future.append(here)
        go(to: stop)
    }

    public func goForward() {
        guard let stop = future.popLast() else { return }
        past.append(here)
        go(to: stop)
    }

    private var here: Stop {
        Stop(selected: id(of: selected), focused: focused, camera: fitted ? nil : journey?.to ?? camera)
    }

    /// Keeps where the user is, who is about to go elsewhere.
    private func leave() {
        past.append(here)
        future = []
        onNavigate?()
    }

    private func go(to stop: Stop) {
        selected = stop.selected.flatMap { id in project.flatMap { Geometry.places($0)(id) } }
        attend()
        go(to: stop.camera ?? whole)
        focused = stop.focused && selected != nil
        fitted = stop.camera == nil
        onNavigate?()
    }

    /// Goes to `place`, so that it fills most of the view.
    public func go(to place: Place) {
        guard let project else { return }
        let part = project.parts[place.part]
        let frame =
            place.file.map { Geometry.frame(of: part.files[$0], in: part) } ?? part.frame.rect
        go(to: camera(showing: frame, margin: place.file == nil ? 44 : 28))
        focused = selected == place
    }

    /// Goes to `end`, smoothly unless the user has asked for less motion.
    public func go(to end: Camera) {
        focused = false
        fitted = false
        guard !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion, window != nil else {
            set(end)
            return
        }
        journey = (camera, end, CACurrentMediaTime(), 0.38)
        run()
    }

    /// Looks through `camera` from the next frame on.
    public func set(_ camera: Camera) {
        focused = false
        journey = nil
        fitted = false
        self.camera = camera
        run()
    }

    private func zoom(by factor: CGFloat) {
        let from = journey?.to ?? camera
        let scale = clamp(from.scale * factor)
        go(to: Camera(center: from.center, scale: scale))
    }

    private func clamp(_ scale: CGFloat) -> CGFloat {
        min(max(scale, scales.lowerBound), scales.upperBound)
    }

    // MARK: Drawing

    /// Has a frame drawn at the display's next one. The link sleeps when
    /// nothing moves, so a map that is only looked at costs nothing.
    private func run() {
        dirty = true
        if link == nil, window != nil {
            link = displayLink(target: self, selector: #selector(frame(_:)))
            link?.add(to: .main, forMode: .common)
        }
        link?.isPaused = false
    }

    @objc private func frame(_ link: CADisplayLink) {
        if let journey {
            let part = min(max((CACurrentMediaTime() - journey.start) / journey.length, 0), 1)
            // Slows down as it arrives.
            camera = journey.from.toward(journey.to, 1 - pow(1 - part, 3))
            if part == 1 { self.journey = nil }
            dirty = true
        }
        guard dirty else {
            link.isPaused = true
            return
        }
        draw()
    }

    /// Draws a frame.
    public func draw() {
        dirty = false
        let start = CACurrentMediaTime()
        labels.begin()
        labels.pixels = window?.backingScaleFactor ?? 2
        let view = Viewport(
            camera: camera, size: bounds.size, top: room.minY, left: safeAreaInsets.left,
            labels: labels)
        let transform = camera.transform(in: bounds.size)
        without {
            for layer in layers {
                layer.world.setAffineTransform(transform)
                layer.move(view)
            }
        }
        showContent()
        if onFrame != nil {
            // What is sent to the display is part of the time a frame takes.
            CATransaction.flush()
            onFrame?(CACurrentMediaTime() - start)
        }
        if labels.waiting { run() }
    }

    /// Lets the content draw once where it is not seen.
    private func warm() {
        guard let content else { return }
        content.frame = CGRect(x: 0, y: 0, width: 820, height: 420)
        content.alphaValue = 0
        content.isHidden = false
        content.warm()
        content.isHidden = true
        content.alphaValue = 1
    }

    /// Shows what is in the file in the middle, once it fills most of the
    /// view: over the file, and wide enough to read.
    private func showContent() {
        guard let content, let project else { return }
        let room = room
        let toward = journey?.to ?? camera
        let middle = toward.world(CGPoint(x: room.midX, y: room.midY), in: bounds.size)
        var tile = CGRect.null
        var file: String?
        let destination = focused ? selected : Geometry.place(at: middle, in: project)
        if !fitted, let place = destination, let at = place.file {
            let part = project.parts[place.part]
            tile = toward.screen(Geometry.frame(of: part.files[at], in: part), in: bounds.size)
            if focused || tile.width > room.width * 0.45 || tile.height > room.height * 0.6 {
                file = part.files[at].id
            }
        }
        if file != entered {
            entered = file
            // Zooming into a file is choosing it, as a double click is.
            if file != nil, !focused {
                selected = destination
                attend()
            }
            // Asked for on the way there, to be there on arrival.
            if let file { content.open(file) } else { content.close() }
        }
        guard file != nil, journey == nil else {
            content.isHidden = true
            return
        }
        var frame = tile.intersection(room.insetBy(dx: 16, dy: 12))
        let width = min(max(frame.width, 820), room.width - 32)
        let height = min(max(frame.height, 420), room.height - 24)
        frame.origin.x = min(max(frame.midX - width / 2, room.minX + 16), room.maxX - 16 - width)
        frame.origin.y = min(max(frame.midY - height / 2, room.minY + 12), room.maxY - 12 - height)
        frame.size = CGSize(width: width, height: height)
        content.frame = frame.integral
        // It goes on behind what is over it, to be scrolled out from there.
        content.covered = max(frame.maxY - (bounds.height - contentCovered), 0)
        content.isHidden = false
    }

    private func paint() {
        effectiveAppearance.performAsCurrentDrawingAppearance {
            without {
                layer?.backgroundColor = theme.color(.background).cgColor
                layers.forEach { $0.paint { self.theme.color($0).cgColor } }
            }
        }
        run()
    }

    /// Core Animation fades every change unless it is told not to.
    private func without(_ change: () -> Void) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        change()
        CATransaction.commit()
    }

    public override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        paint()
    }

    public override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        link?.invalidate()
        link = nil
        if window != nil { run() }
    }

    public override func layout() {
        super.layout()
        if fitted, journey == nil { camera = whole }
        draw()
        describe()
    }

    // MARK: Hands

    public override func scrollWheel(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        let fingers = event.hasPreciseScrollingDeltas
        if event.modifierFlags.contains(.command) || !fingers {
            let factor = exp(event.scrollingDeltaY * (fingers ? 0.01 : 0.12))
            set(camera.zoomed(to: clamp(camera.scale * factor), at: point, in: bounds.size))
        } else {
            pan(event.scrollingDeltaX, event.scrollingDeltaY)
        }
        look(at: point)
    }

    public override func magnify(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        let scale = clamp(camera.scale * (1 + event.magnification))
        set(camera.zoomed(to: scale, at: point, in: bounds.size))
    }

    public override func smartMagnify(with event: NSEvent) {
        enter(at: convert(event.locationInWindow, from: nil))
    }

    public override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        dragged = false
    }

    public override func mouseDragged(with event: NSEvent) {
        dragged = true
        pan(event.deltaX, event.deltaY)
    }

    public override func mouseUp(with event: NSEvent) {
        guard !dragged else { return }
        let point = convert(event.locationInWindow, from: nil)
        if event.clickCount == 2 {
            enter(at: point)
        } else {
            focused = false
            selected = place(at: point)
            attend()
        }
    }

    public override func mouseMoved(with event: NSEvent) {
        look(at: convert(event.locationInWindow, from: nil))
    }

    public override func mouseExited(with event: NSEvent) {
        pointed = nil
        attend()
    }

    /// The buttons on the side of a mouse go back and forward.
    public override func otherMouseUp(with event: NSEvent) {
        switch event.buttonNumber {
        case 3: goBack()
        case 4: goForward()
        default: super.otherMouseUp(with: event)
        }
    }

    public override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(
            NSTrackingArea(
                rect: .zero,
                options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect],
                owner: self))
    }

    public override func keyDown(with event: NSEvent) {
        let step: CGFloat = 80
        switch event.specialKey {
        case .leftArrow?: pan(step, 0)
        case .rightArrow?: pan(-step, 0)
        case .upArrow?: pan(0, step)
        case .downArrow?: pan(0, -step)
        case .carriageReturn?: if let id = id(of: selected) { go(to: id) }
        default: super.keyDown(with: event)
        }
    }

    /// Escape goes back out: from a file to its part, and then to all.
    public override func cancelOperation(_ sender: Any?) {
        if fitted {
            selected = nil
        } else if let place = selected, place.file != nil {
            leave()
            selected = Place(part: place.part)
            go(to: Place(part: place.part))
        } else {
            showAll(sender)
        }
        attend()
    }

    private func pan(_ x: CGFloat, _ y: CGFloat) {
        var next = camera
        next.center.x -= x / camera.scale
        next.center.y -= y / camera.scale
        // Some of the project always stays in reach.
        if let project {
            let all = Geometry.bounds(of: project)
            next.center.x = min(max(next.center.x, all.minX), all.maxX)
            next.center.y = min(max(next.center.y, all.minY), all.maxY)
        }
        set(next)
    }

    /// Goes to the part at `point`, or to the file if the part is what is
    /// looked at already.
    private func enter(at point: CGPoint) {
        guard let project, let place = place(at: point) else {
            showAll(nil)
            return
        }
        let part = camera.screen(project.parts[place.part].frame.rect, in: bounds.size)
        let near = part.width > bounds.width * 0.6 || part.height > bounds.height * 0.6
        leave()
        selected = near ? place : Place(part: place.part)
        attend()
        if let selected { go(to: selected) }
    }

    /// What is at `point` in the view: a part while its files are too small
    /// to tell apart.
    private func place(at point: CGPoint) -> Place? {
        guard let project,
            let place = Geometry.place(at: camera.world(point, in: bounds.size), in: project)
        else { return nil }
        let width = project.parts[place.part].frame.rect.width * camera.scale
        return Viewport.files(inWidth: width) == 1 ? place : Place(part: place.part)
    }

    private func look(at point: CGPoint) {
        let place = place(at: point)
        guard place != pointed else { return }
        pointed = place
        attend()
    }

    private func attend() {
        layers.forEach { $0.attend(to: pointed, selected: selected) }
        run()
    }

    // MARK: Said aloud

    /// Tells VoiceOver of the parts.
    private func describe() {
        guard let project else { return }
        setAccessibilityChildren(
            project.parts.map { part in
                let element = NSAccessibilityElement()
                element.setAccessibilityParent(self)
                element.setAccessibilityRole(.group)
                let changed = part.files.filter { $0.change != nil }.count
                element.setAccessibilityLabel(
                    "\(part.name), \(part.files.count) files, \(changed) changed")
                let place = camera.screen(part.frame.rect, in: bounds.size)
                element.setAccessibilityFrameInParentSpace(
                    CGRect(
                        x: place.minX, y: bounds.height - place.maxY, width: place.width,
                        height: place.height))
                return element
            })
    }
}
