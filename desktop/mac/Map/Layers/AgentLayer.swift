import AppKit
import Client
import Theme

/// Where the agent is, and where it has been.
@MainActor
public final class AgentLayer: MapLayer {
    private var project: Project?
    /// The file or folder it is at, and the ones it was at, by their paths.
    private var now: String?
    private var before: [String] = []
    private var frames: (now: CGRect?, before: [CGRect]) = (nil, [])
    private let marker = CALayer()
    private lazy var trail = Pool(in: screen)
    private var color = CGColor.black

    /// So that a file too small to see can still be found.
    private static let least: CGFloat = 12

    public override init() {
        super.init()
        marker.zPosition = 1
        marker.borderWidth = 2.5
        marker.cornerCurve = .continuous
        marker.isHidden = true
        screen.addSublayer(marker)
    }

    /// Has the agent at `path` in the project, or, with none, somewhere
    /// that is not on the map.
    public func go(to path: String?) {
        if let now, now != path, !before.contains(now) { before.append(now) }
        now = path
        find()
    }

    /// Forgets where the agent was.
    public func clear() {
        now = nil
        before = []
        find()
    }

    public override func show(_ project: Project) {
        self.project = project
        find()
    }

    public override func paint(_ color: (Theme.Role) -> CGColor) {
        self.color = color(.agent)
        marker.borderColor = self.color
        marker.backgroundColor = self.color.copy(alpha: 0.16)
    }

    public override func move(_ view: Viewport) {
        marker.isHidden = frames.now == nil
        if let now = frames.now {
            place(marker, view.screen(now).insetBy(dx: -2, dy: -2))
        }
        trail.begin()
        for frame in frames.before {
            let place = view.screen(frame)
            guard view.sees(place) else { continue }
            let layer = trail.next()
            layer.isHidden = false
            layer.borderWidth = 1.5
            layer.borderColor = color.copy(alpha: 0.55)
            layer.cornerCurve = .continuous
            self.place(layer, place)
        }
        trail.end()
    }

    private func place(_ layer: CALayer, _ frame: CGRect) {
        let (width, height) = (max(frame.width, Self.least), max(frame.height, Self.least))
        layer.frame = CGRect(
            x: frame.midX - width / 2, y: frame.midY - height / 2, width: width, height: height)
        layer.cornerRadius = min(4, min(width, height) / 4)
    }

    private func find() {
        frames = (now.flatMap(frame), before.compactMap(frame))
        breathe(frames.now != nil)
    }

    /// Where the file or folder at `path` is on the map: a folder is all
    /// the files in it.
    private func frame(_ path: String) -> CGRect? {
        guard let project else { return nil }
        var around = CGRect.null
        for part in project.parts {
            if part.id == path { return part.frame.rect }
            for file in part.files where file.id == path || file.id.hasPrefix(path + "/") {
                around = around.union(Geometry.frame(of: file, in: part))
            }
        }
        return around.isNull ? nil : around
    }

    /// The marker pulses while the agent is there, unless the user has
    /// asked for less motion.
    private func breathe(_ on: Bool) {
        let still = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        guard on, !still else {
            marker.removeAnimation(forKey: "breathe")
            return
        }
        guard marker.animation(forKey: "breathe") == nil else { return }
        let pulse = CABasicAnimation(keyPath: "opacity")
        pulse.fromValue = 1
        pulse.toValue = 0.45
        pulse.duration = 0.8
        pulse.autoreverses = true
        pulse.repeatCount = .infinity
        pulse.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        marker.add(pulse, forKey: "breathe")
    }
}
