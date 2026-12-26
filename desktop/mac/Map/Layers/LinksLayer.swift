import AppKit
import Client
import Theme

/// Which part uses which: of the part pointed at or selected, and the ones
/// that are new. All of them at once would be a tangle.
@MainActor
public final class LinksLayer: MapLayer {
    private struct Line {
        let from: Int
        let to: Int
        let new: Bool
        let start: CGPoint
        let end: CGPoint
        let line = CALayer()
        let dot = CALayer()
    }

    private var lines: [Line] = []
    private var about: Int?
    private var link = CGColor.black
    private var newLink = CGColor.black

    public override func show(_ project: Project) {
        world.sublayers?.forEach { $0.removeFromSuperlayer() }
        about = nil
        let at = Dictionary(
            uniqueKeysWithValues: project.parts.enumerated().map { ($1.id, $0) })
        lines = project.links.compactMap { link in
            guard let from = at[link.from], let to = at[link.to] else { return nil }
            let (a, b) = (project.parts[from].frame.rect, project.parts[to].frame.rect)
            let line = Line(
                from: from, to: to, new: link.new, start: Self.edge(of: a, toward: b),
                end: Self.edge(of: b, toward: a))
            world.addSublayer(line.line)
            world.addSublayer(line.dot)
            return line
        }
    }

    public override func paint(_ color: (Theme.Role) -> CGColor) {
        link = color(.link)
        newLink = color(.newLink)
        for line in lines {
            line.line.backgroundColor = line.new ? newLink : link
            line.dot.backgroundColor = line.line.backgroundColor
        }
    }

    public override func attend(to place: Place?, selected: Place?) {
        about = selected?.part ?? place?.part
    }

    public override func move(_ view: Viewport) {
        for line in lines {
            let shown = line.from == about || line.to == about || (about == nil && line.new)
            line.line.isHidden = !shown
            line.dot.isHidden = !shown
            guard shown else { continue }
            // As thick at any zoom.
            let thick = (line.new ? 1.5 : 1) / view.camera.scale
            let (dx, dy) = (line.end.x - line.start.x, line.end.y - line.start.y)
            line.line.anchorPoint = CGPoint(x: 0, y: 0.5)
            line.line.bounds = CGRect(x: 0, y: 0, width: hypot(dx, dy), height: thick)
            line.line.position = line.start
            line.line.setAffineTransform(CGAffineTransform(rotationAngle: atan2(dy, dx)))
            // The dot is at the part that is used.
            line.dot.bounds = CGRect(x: 0, y: 0, width: thick * 4, height: thick * 4)
            line.dot.cornerRadius = thick * 2
            line.dot.position = line.end
        }
    }

    /// Where the line from the middle of `a` to that of `b` leaves `a`.
    static func edge(of a: CGRect, toward b: CGRect) -> CGPoint {
        let (dx, dy) = (b.midX - a.midX, b.midY - a.midY)
        let share = min(
            dx == 0 ? .infinity : a.width / 2 / abs(dx),
            dy == 0 ? .infinity : a.height / 2 / abs(dy), 1)
        return CGPoint(x: a.midX + dx * share, y: a.midY + dy * share)
    }
}
