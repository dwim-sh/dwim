import AppKit
import Client
import Theme

/// Which files changed, and by how much.
@MainActor
public final class ChangesLayer: MapLayer {
    private struct Changed {
        let frame: CGRect
        let name: String
        let change: Change
        let isPart: Bool
        let gone: Bool
        let layer: CALayer?
    }

    private var changed: [Changed] = []
    private lazy var counts = Pool(in: screen)
    private var added = CGColor.black
    private var removed = CGColor.black

    public override func show(_ project: Project) {
        world.sublayers?.forEach { $0.removeFromSuperlayer() }
        changed = []
        for part in project.parts {
            var total: Change?
            for file in part.files {
                guard let change = file.change else { continue }
                let layer = CALayer()
                layer.frame = Geometry.frame(of: file, in: part)
                layer.cornerRadius = min(3, min(layer.frame.width, layer.frame.height) / 4)
                world.addSublayer(layer)
                changed.append(
                    Changed(
                        frame: layer.frame, name: file.name, change: change, isPart: false,
                        gone: file.gone, layer: layer))
                total = (total ?? Change(added: 0, removed: 0)) + change
            }
            if let total {
                changed.append(
                    Changed(
                        frame: part.frame.rect, name: part.name, change: total, isPart: true,
                        gone: false, layer: nil))
            }
        }
    }

    public override func paint(_ color: (Theme.Role) -> CGColor) {
        added = color(.added)
        removed = color(.removed)
        let fill = color(.changed)
        let gone = color(.removed).copy(alpha: 0.4)
        changed.forEach { $0.layer?.backgroundColor = $0.gone ? gone : fill }
    }

    public override func move(_ view: Viewport) {
        counts.begin()
        for one in changed {
            let place = view.screen(one.frame)
            guard view.sees(place.insetBy(dx: 0, dy: -24)) else { continue }
            let (plus, minus) = ("+\(one.change.added)", "−\(one.change.removed)")
            let first = one.change.added > 0 ? view.labels.width(plus, .detail) + 5 : 0
            let second = one.change.removed > 0 ? view.labels.width(minus, .detail) : 0
            var point: CGPoint
            if one.isPart {
                // At the end of the line the part's name is on.
                let name = view.labels.width(one.name, .title)
                guard name + first + second + 14 <= place.width else { continue }
                let y = min(max(place.minY - 18, view.top + 6), place.maxY)
                point = CGPoint(
                    x: min(place.maxX, view.size.width - 12) - first - second - 2, y: y)
            } else {
                // Under the file's name, where that is.
                guard place.height > 34, first + second + 12 <= place.width,
                    view.labels.file(one.name, in: place.width - 12) != nil
                else { continue }
                point = CGPoint(x: place.minX + 6, y: place.minY + 20)
            }
            if first > 0 { view.labels.put(plus, .detail, added, in: counts.next(), at: point) }
            point.x += first
            if second > 0 { view.labels.put(minus, .detail, removed, in: counts.next(), at: point) }
        }
        counts.end()
    }
}
