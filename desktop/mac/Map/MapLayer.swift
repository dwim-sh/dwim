import AppKit
import Client
import Theme

/// Something drawn on the map, such as the changes or the links. Each is
/// on its own: one can be taken away, or another added, and the rest stay
/// as they are.
@MainActor
open class MapLayer {
    /// What is drawn on the map itself, and is zoomed with it.
    public let world = CALayer()
    /// What keeps its size, and is moved with the map.
    public let screen = CALayer()

    public init() {
        world.anchorPoint = .zero
        world.allowsGroupOpacity = false
        screen.anchorPoint = .zero
    }

    /// Makes what is drawn for `project`.
    open func show(_ project: Project) {}

    /// Colours it. `color` is for the light or dark the window is in now.
    open func paint(_ color: (Theme.Role) -> CGColor) {}

    /// Places what keeps its size for what is seen now. It runs for every
    /// frame while the map moves.
    open func move(_ view: Viewport) {}

    /// The part or file that is pointed at or selected has changed.
    open func attend(to place: Place?, selected: Place?) {}
}

/// Shows what is in a file, where the file is on the map. The map knows
/// where that is, and nothing of what is shown.
@MainActor
public protocol FileContent: NSView {
    /// Shows the file at `path`, which it may show already but has changed.
    func open(_ path: String)
    /// No file is looked at any more.
    func close()
    func use(_ theme: Theme)
    /// Draws something once, before there is a file to show: the first time
    /// takes longer than a frame.
    func warm()
    /// The room at its bottom that something else is over.
    var covered: CGFloat { get set }
}

/// What is seen of the map in a frame.
@MainActor
public struct Viewport {
    public let camera: Camera
    public let size: CGSize
    /// The room at the top that the toolbar is over.
    public let top: CGFloat
    /// The room at the left that the sidebar is over.
    public let left: CGFloat
    public let labels: Labels

    public func screen(_ rect: CGRect) -> CGRect {
        camera.screen(rect, in: size)
    }

    /// Whether any of `rect`, a place in the view, is seen.
    public func sees(_ rect: CGRect) -> Bool {
        rect.maxX > 0 && rect.maxY > 0 && rect.minX < size.width && rect.minY < size.height
    }

    /// How much the files of a part that is `width` wide in the view show:
    /// 0 when it is too small for them, 1 when they are plain to see.
    public static func files(inWidth width: CGFloat) -> CGFloat {
        min(max((width - 30) / 30, 0), 1)
    }
}

/// A part, or a file in one, by where they are in the project.
public struct Place: Equatable, Sendable {
    public let part: Int
    public let file: Int?

    public init(part: Int, file: Int? = nil) {
        self.part = part
        self.file = file
    }
}

extension Project {
    /// What the part or file at `place` is called.
    func id(of place: Place) -> String {
        place.file.map { parts[place.part].files[$0].id } ?? parts[place.part].id
    }
}

/// Where things are on the map.
public enum Geometry {
    /// The room around a part's files.
    static let edge: CGFloat = 5
    /// The room between two files.
    static let gap: CGFloat = 1.5

    /// Where `file` of `part` is on the map.
    public static func frame(of file: File, in part: Part) -> CGRect {
        let inside = part.frame.rect.insetBy(dx: edge, dy: edge)
        let unit = file.frame.rect
        let whole = CGRect(
            x: inside.minX + unit.minX * inside.width, y: inside.minY + unit.minY * inside.height,
            width: unit.width * inside.width, height: unit.height * inside.height)
        // The gap is never more than a small file can spare.
        return whole.insetBy(
            dx: min(gap / 2, whole.width * 0.1), dy: min(gap / 2, whole.height * 0.1))
    }

    /// What is around everything in `project`.
    public static func bounds(of project: Project) -> CGRect {
        project.parts.reduce(CGRect.null) { $0.union($1.frame.rect) }
    }

    /// Finds the file, or the part, with an id in `project`.
    static func places(_ project: Project) -> (String) -> Place? {
        { id in
            for (at, part) in project.parts.enumerated() {
                if part.id == id { return Place(part: at) }
                if let file = part.files.firstIndex(where: { $0.id == id }) {
                    return Place(part: at, file: file)
                }
            }
            return nil
        }
    }

    /// What is at `point` on the map, if anything.
    public static func place(at point: CGPoint, in project: Project) -> Place? {
        guard let at = project.parts.firstIndex(where: { $0.frame.rect.contains(point) })
        else { return nil }
        let part = project.parts[at]
        return Place(
            part: at, file: part.files.firstIndex { frame(of: $0, in: part).contains(point) })
    }
}

/// Labels for things there may be thousands of: a layer is made when one
/// is first seen, and used again when it is not.
@MainActor
final class Pool {
    private let parent: CALayer
    private var layers: [CALayer] = []
    private var used = 0

    init(in parent: CALayer) {
        self.parent = parent
    }

    func begin() {
        used = 0
    }

    func next() -> CALayer {
        if used == layers.count {
            let layer = CALayer()
            parent.addSublayer(layer)
            layers.append(layer)
        }
        used += 1
        return layers[used - 1]
    }

    /// Hides the ones not used in this frame.
    func end() {
        for layer in layers[used...] where !layer.isHidden { layer.isHidden = true }
    }
}
