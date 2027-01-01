import AppKit
import Client
import Theme

/// Which of the files that changed have changed in another work too, by a
/// dashed line around them.
@MainActor
public final class SharedLayer: MapLayer {
    private var project: Project?
    private var paths: Set<String> = []
    private var outlines: [(frame: CGRect, layer: CAShapeLayer)] = []
    private var color = CGColor.black

    /// Marks the files at `paths`.
    public func mark(_ paths: Set<String>) {
        guard paths != self.paths else { return }
        self.paths = paths
        find()
    }

    public override func show(_ project: Project) {
        self.project = project
        find()
    }

    public override func paint(_ color: (Theme.Role) -> CGColor) {
        self.color = color(.text)
        outlines.forEach { $0.layer.strokeColor = self.color }
    }

    public override func move(_ view: Viewport) {
        for (frame, layer) in outlines {
            let place = view.screen(frame).insetBy(dx: 2, dy: 2)
            layer.isHidden = !view.sees(place) || place.width < 4 || place.height < 4
            if !layer.isHidden { layer.path = CGPath(rect: place, transform: nil) }
        }
    }

    private func find() {
        outlines.forEach { $0.layer.removeFromSuperlayer() }
        outlines = []
        for part in project?.parts ?? [] {
            for file in part.files where paths.contains(file.id) {
                let layer = CAShapeLayer()
                layer.fillColor = nil
                layer.strokeColor = color
                layer.lineWidth = 1.5
                layer.lineDashPattern = [4, 3]
                screen.addSublayer(layer)
                outlines.append((Geometry.frame(of: file, in: part), layer))
            }
        }
    }
}
