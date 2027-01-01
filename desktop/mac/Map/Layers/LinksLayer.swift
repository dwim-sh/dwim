import AppKit
import Client
import Theme

/// Which uses which. All the links between parts are faint, under the
/// parts; those of the part or file that is selected or pointed at are
/// over them, with an arrow at what is used, and one colour for what it
/// uses and another for what uses it.
@MainActor
public final class LinksLayer: MapLayer {
    /// The links one way from what is attended to.
    private struct Way {
        let lines = CAShapeLayer()
        let heads = CAShapeLayer()
        let ends = CAShapeLayer()
        var others: [CGRect] = []
        var layers: [CAShapeLayer] { [lines, heads, ends] }
    }

    private let all = CAShapeLayer()
    private let new = CAShapeLayer()
    private var uses = Way()
    private var usedBy = Way()
    private var about: CGRect?
    private var project: Project?
    private var links: Links?
    private var places: [String: CGRect] = [:]

    public override init() {
        super.init()
        for layer in [all, new] {
            layer.fillColor = nil
            world.addSublayer(layer)
        }
        for layer in usedBy.layers + uses.layers {
            layer.fillColor = nil
            layer.lineCap = .round
            screen.addSublayer(layer)
        }
    }

    public override func show(_ project: Project) {
        self.project = project
        links = Links(project)
        places = [:]
        for part in project.parts {
            for file in part.files { places[file.id] = Geometry.frame(of: file, in: part) }
        }
        let parts = Dictionary(
            project.parts.map { ($0.id, $0.frame.rect) }, uniquingKeysWith: { one, _ in one })
        places.merge(parts) { _, part in part }
        for (layer, isNew) in [(all, false), (new, true)] {
            let path = CGMutablePath()
            for link in project.links where link.new == isNew {
                guard let from = parts[link.from], let to = parts[link.to] else { continue }
                Arrow(from: from, to: to).map { $0.add(to: path) }
            }
            layer.path = path
        }
    }

    public override func paint(_ color: (Theme.Role) -> CGColor) {
        all.strokeColor = color(.quiet).copy(alpha: 0.4)
        new.strokeColor = color(.newLink)
        for (way, color) in [(uses, color(.uses)), (usedBy, color(.usedBy))] {
            way.lines.strokeColor = color
            way.heads.fillColor = color
            way.ends.strokeColor = color
        }
    }

    public override func attend(to place: Place?, selected: Place?) {
        about = nil
        (uses.others, usedBy.others) = ([], [])
        guard let place = selected ?? place, let project, let links else { return }
        let id = project.id(of: place)
        about = places[id]
        uses.others = links.uses(id).compactMap { places[$0] }
        usedBy.others = links.usedBy(id).compactMap { places[$0] }
    }

    public override func move(_ view: Viewport) {
        // As thick at any zoom.
        all.lineWidth = 1 / view.camera.scale
        new.lineWidth = 2 / view.camera.scale
        draw(uses, view) { Arrow(from: $0, to: $1) }
        draw(usedBy, view) { Arrow(from: $1, to: $0) }
    }

    private func draw(_ way: Way, _ view: Viewport, _ arrow: (CGRect, CGRect) -> Arrow?) {
        way.layers.forEach { $0.isHidden = about == nil || way.others.isEmpty }
        guard let about, !way.others.isEmpty else { return }
        let (lines, heads, ends) = (CGMutablePath(), CGMutablePath(), CGMutablePath())
        let own = view.screen(about)
        for other in way.others {
            let other = view.screen(other)
            let round = min(9 * view.camera.scale, other.width / 6, other.height / 6, 12)
            ends.addRoundedRect(in: other, cornerWidth: round, cornerHeight: round)
            // Between neighbours the outline says it all.
            guard let arrow = arrow(own, other), arrow.length > 14 else { continue }
            arrow.add(to: lines)
            arrow.addHead(to: heads)
        }
        (way.lines.path, way.heads.path, way.ends.path) = (lines, heads, ends)
        way.lines.lineWidth = 1.75
        way.ends.lineWidth = 1.5
        // Many at once are to be seen through.
        way.lines.opacity = way.others.count > 14 ? 0.45 : 0.95
    }
}

/// A line from the edge of one place to that of another. It bends a little
/// to one side, so that one there and one back are two.
struct Arrow {
    let start: CGPoint
    let end: CGPoint
    let bend: CGPoint
    let length: CGFloat

    /// There is none between places that are on each other.
    init?(from a: CGRect, to b: CGRect) {
        start = Self.edge(of: a, toward: b)
        end = Self.edge(of: b, toward: a)
        let (dx, dy) = (end.x - start.x, end.y - start.y)
        length = hypot(dx, dy)
        guard length > 1, !a.intersects(b) else { return nil }
        bend = CGPoint(x: (start.x + end.x) / 2 - dy * 0.12, y: (start.y + end.y) / 2 + dx * 0.12)
    }

    func add(to path: CGMutablePath) {
        path.move(to: start)
        path.addQuadCurve(to: end, control: bend)
    }

    func addHead(to path: CGMutablePath) {
        let angle = atan2(end.y - bend.y, end.x - bend.x)
        let corner = { (turn: CGFloat) in
            CGPoint(x: end.x - 10 * cos(angle + turn), y: end.y - 10 * sin(angle + turn))
        }
        path.move(to: end)
        path.addLine(to: corner(0.45))
        path.addLine(to: corner(-0.45))
        path.closeSubpath()
    }

    /// Where the line from the middle of `a` to that of `b` leaves `a`.
    private static func edge(of a: CGRect, toward b: CGRect) -> CGPoint {
        let (dx, dy) = (b.midX - a.midX, b.midY - a.midY)
        let share = min(
            dx == 0 ? .infinity : a.width / 2 / abs(dx),
            dy == 0 ? .infinity : a.height / 2 / abs(dy), 1)
        return CGPoint(x: a.midX + dx * share, y: a.midY + dy * share)
    }
}
