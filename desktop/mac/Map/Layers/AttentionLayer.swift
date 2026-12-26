import AppKit
import Client
import Theme

/// An outline around what is pointed at, and around what is selected.
@MainActor
public final class AttentionLayer: MapLayer {
    private let pointed = CALayer()
    private let chosen = CALayer()
    private var frames: (pointed: CGRect?, chosen: CGRect?)
    private var project: Project?

    public override init() {
        super.init()
        screen.addSublayer(pointed)
        screen.addSublayer(chosen)
        for layer in [pointed, chosen] { layer.cornerCurve = .continuous }
        pointed.borderWidth = 1
        chosen.borderWidth = 2
    }

    public override func show(_ project: Project) {
        self.project = project
        frames = (nil, nil)
    }

    public override func paint(_ color: (Theme.Role) -> CGColor) {
        pointed.borderColor = color(.quiet)
        chosen.borderColor = color(.selected)
    }

    public override func attend(to place: Place?, selected: Place?) {
        frames = (place == selected ? nil : frame(place), frame(selected))
    }

    public override func move(_ view: Viewport) {
        for (layer, frame) in [(pointed, frames.pointed), (chosen, frames.chosen)] {
            layer.isHidden = frame == nil
            guard let frame else { continue }
            layer.frame = view.screen(frame).insetBy(dx: -1, dy: -1)
            layer.cornerRadius = min(9 * view.camera.scale, layer.frame.height / 6, 12)
        }
    }

    private func frame(_ place: Place?) -> CGRect? {
        guard let place, let project else { return nil }
        let part = project.parts[place.part]
        return place.file.map { Geometry.frame(of: part.files[$0], in: part) } ?? part.frame.rect
    }
}
