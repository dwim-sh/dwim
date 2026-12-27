import AppKit
import Client
import Theme

/// The parts and their files, with their names.
@MainActor
public final class PartsLayer: MapLayer {
    private var parts: [Part] = []
    private var frames: [[CGRect]] = []
    private var cards: [CALayer] = []
    private var files: [CALayer] = []
    private var titles: [CALayer] = []
    private lazy var names = Pool(in: screen)
    private var text = CGColor.black
    private var quiet = CGColor.black

    public override func show(_ project: Project) {
        (cards + files + titles).forEach { $0.removeFromSuperlayer() }
        (cards, files, titles) = ([], [], [])
        parts = project.parts
        frames = parts.map { part in part.files.map { Geometry.frame(of: $0, in: part) } }
        for (part, frames) in zip(parts, frames) {
            let card = CALayer()
            card.frame = part.frame.rect
            card.cornerRadius = 9
            card.cornerCurve = .continuous
            world.addSublayer(card)
            cards.append(card)
            let group = CALayer()
            group.allowsGroupOpacity = false
            for frame in frames {
                let file = CALayer()
                file.frame = frame
                file.cornerRadius = min(3, min(frame.width, frame.height) / 4)
                group.addSublayer(file)
            }
            world.addSublayer(group)
            files.append(group)
            let title = CALayer()
            screen.addSublayer(title)
            titles.append(title)
        }
    }

    public override func paint(_ color: (Theme.Role) -> CGColor) {
        text = color(.text)
        quiet = color(.quiet)
        let (part, file) = (color(.part), color(.file))
        cards.forEach { $0.backgroundColor = part }
        files.forEach { $0.sublayers?.forEach { $0.backgroundColor = file } }
    }

    public override func move(_ view: Viewport) {
        names.begin()
        for (at, part) in parts.enumerated() {
            let place = view.screen(part.frame.rect)
            let shown = Viewport.files(inWidth: place.width)
            let seen = view.sees(place.insetBy(dx: 0, dy: -24))
            files[at].isHidden = shown == 0 || !seen
            files[at].opacity = Float(shown)
            guard seen else {
                titles[at].isHidden = true
                continue
            }
            title(at, place, view)
            if shown == 1 { name(at, view) }
        }
        names.end()
    }

    /// The part's name, above it; at the top of the view while the part
    /// goes past it.
    private func title(_ at: Int, _ place: CGRect, _ view: Viewport) {
        let room = place.width + 24 * view.camera.scale
        // The room between two parts, which the larger name is not to leave.
        let whole = 30 * view.camera.scale >= 20 && view.labels.width(parts[at].name, .title) <= room
        let style = whole ? Labels.Style.title : .smallTitle
        guard let name = view.labels.cut(parts[at].name, style, to: room) else {
            titles[at].isHidden = true
            return
        }
        let above = place.minY - (style == .title ? 20 : 15)
        view.labels.put(
            name, style, text, in: titles[at],
            at: CGPoint(x: max(place.minX + 1, view.left + 12), y: min(max(above, view.top + 4), place.maxY)))
    }

    /// The names of the files that have the room for them.
    private func name(_ at: Int, _ view: Viewport) {
        for (file, frame) in zip(parts[at].files, frames[at]) {
            let place = view.screen(frame)
            guard place.width > 24, place.height > 18, view.sees(place),
                let name = view.labels.file(file.name, in: place.width - 12)
            else { continue }
            view.labels.put(
                name, .file, text, in: names.next(),
                at: CGPoint(x: place.minX + 6, y: place.minY + 4))
            guard place.height > 74, let about = file.about,
                view.labels.width(about, .detail) + 12 <= place.width
            else { continue }
            view.labels.put(
                about, .detail, quiet, in: names.next(),
                at: CGPoint(x: place.minX + 6, y: place.minY + 38))
        }
    }
}
