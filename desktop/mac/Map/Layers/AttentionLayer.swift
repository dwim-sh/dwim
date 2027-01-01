import AppKit
import Client
import Theme

/// An outline around what is pointed at, with its name where that is not
/// on it, and around what is selected. What is not linked to what is
/// selected steps back.
@MainActor
public final class AttentionLayer: MapLayer {
    private let pointed = CALayer()
    private let chosen = CALayer()
    private let veil = CAShapeLayer()
    private let tag = CALayer()
    private let name = CALayer()
    private var frames: (pointed: CGRect?, chosen: CGRect?)
    private var pointedFile: File?
    private var selected: Place?
    private var project: Project?
    private var links: Links?
    private var text = CGColor.black

    public override init() {
        super.init()
        veil.fillRule = .evenOdd
        world.addSublayer(veil)
        for layer in [pointed, chosen, tag, name] { screen.addSublayer(layer) }
        for layer in [pointed, chosen, tag] { layer.cornerCurve = .continuous }
        pointed.borderWidth = 1
        chosen.borderWidth = 2.5
        tag.borderWidth = 1
        tag.cornerRadius = 5
    }

    public override func show(_ project: Project) {
        self.project = project
        links = Links(project)
        (frames, pointedFile, selected) = ((nil, nil), nil, nil)
        veil.isHidden = true
    }

    public override func paint(_ color: (Theme.Role) -> CGColor) {
        pointed.borderColor = color(.text)
        chosen.borderColor = color(.selected)
        veil.fillColor = color(.background).copy(alpha: 0.62)
        tag.backgroundColor = color(.part)
        tag.borderColor = color(.link)
        text = color(.text)
    }

    public override func attend(to place: Place?, selected: Place?) {
        frames = (place == selected ? nil : frame(place), frame(selected))
        pointedFile =
            place.flatMap { place in place.file.map { project?.parts[place.part].files[$0] } } ?? nil
        guard selected != self.selected || veil.path == nil else { return }
        self.selected = selected
        cover()
    }

    public override func move(_ view: Viewport) {
        for (layer, frame) in [(pointed, frames.pointed), (chosen, frames.chosen)] {
            layer.isHidden = frame == nil
            guard let frame else { continue }
            layer.frame = view.screen(frame).insetBy(dx: -1, dy: -1)
            layer.cornerRadius = min(9 * view.camera.scale, layer.frame.height / 6, 12)
        }
        say(view)
    }

    /// Says what the file that is pointed at is called, if there was no room
    /// for all of it on the file.
    private func say(_ view: Viewport) {
        tag.isHidden = true
        name.isHidden = true
        guard let file = pointedFile, let frame = frames.pointed ?? frames.chosen else { return }
        let place = view.screen(frame)
        guard view.labels.file(file.name, in: place.width - 12) != file.name || place.height <= 18
        else { return }
        let width = view.labels.width(file.name, .file) + 14
        let x = min(max(place.midX - width / 2, view.left + 8), view.size.width - width - 8)
        let y = place.minY - 28 < view.top ? place.maxY + 5 : place.minY - 28
        view.labels.put(file.name, .file, text, in: name, at: CGPoint(x: x + 7, y: y + 4))
        tag.frame = CGRect(x: x, y: y, width: width, height: 23)
        tag.isHidden = name.isHidden
    }

    /// Covers all but what is selected and what it is linked to.
    private func cover() {
        veil.isHidden = true
        guard let selected, let project, let links else { return }
        let id = project.id(of: selected)
        let near = Set(links.uses(id) + links.usedBy(id))
        // With no links known there is nothing to tell apart.
        guard !near.isEmpty else { return }
        let path = CGMutablePath()
        let all = Geometry.bounds(of: project)
        path.addRect(all.insetBy(dx: -all.width, dy: -all.height))
        for part in project.parts {
            if selected.file == nil {
                if part.id == id || near.contains(part.id) { path.addRect(part.frame.rect) }
                continue
            }
            for file in part.files where file.id == id || near.contains(file.id) {
                path.addRect(Geometry.frame(of: file, in: part))
            }
        }
        veil.path = path
        veil.isHidden = false
    }

    private func frame(_ place: Place?) -> CGRect? {
        guard let place, let project else { return nil }
        let part = project.parts[place.part]
        return place.file.map { Geometry.frame(of: part.files[$0], in: part) } ?? part.frame.rect
    }
}
