import CoreGraphics
import Foundation

/// What of the map is seen: the point in the middle, and how large.
public struct Camera: Equatable, Sendable {
    public var center: CGPoint
    public var scale: CGFloat

    public init(center: CGPoint, scale: CGFloat) {
        self.center = center
        self.scale = scale
    }

    /// The camera that shows all of `rect` in a view of `size`, with
    /// `margin` points around it.
    public init(showing rect: CGRect, in size: CGSize, margin: CGFloat) {
        let width = max(size.width - margin * 2, 1)
        let height = max(size.height - margin * 2, 1)
        center = CGPoint(x: rect.midX, y: rect.midY)
        scale = min(width / max(rect.width, 1), height / max(rect.height, 1))
    }

    /// Where `rect` on the map is in a view of `size`.
    public func screen(_ rect: CGRect, in size: CGSize) -> CGRect {
        CGRect(
            x: (rect.minX - center.x) * scale + size.width / 2,
            y: (rect.minY - center.y) * scale + size.height / 2,
            width: rect.width * scale, height: rect.height * scale)
    }

    /// The point on the map at `point` in a view of `size`.
    public func world(_ point: CGPoint, in size: CGSize) -> CGPoint {
        CGPoint(
            x: (point.x - size.width / 2) / scale + center.x,
            y: (point.y - size.height / 2) / scale + center.y)
    }

    /// From the map to a view of `size`.
    public func transform(in size: CGSize) -> CGAffineTransform {
        CGAffineTransform(
            a: scale, b: 0, c: 0, d: scale,
            tx: size.width / 2 - center.x * scale, ty: size.height / 2 - center.y * scale)
    }

    /// Zoomed to `scale`, with what is at `point` staying there.
    public func zoomed(to scale: CGFloat, at point: CGPoint, in size: CGSize) -> Camera {
        let held = world(point, in: size)
        return Camera(
            center: CGPoint(
                x: held.x - (point.x - size.width / 2) / scale,
                y: held.y - (point.y - size.height / 2) / scale),
            scale: scale)
    }

    /// The camera `part` of the way to `end`, by which the size changes
    /// evenly to the eye.
    public func toward(_ end: Camera, _ part: CGFloat) -> Camera {
        let scale = self.scale * pow(end.scale / self.scale, part)
        // The middle moves with the size, so that the place zoomed to does
        // not first run out of view.
        let moved =
            abs(end.scale - self.scale) < self.scale * 0.001
            ? part : (1 / self.scale - 1 / scale) / (1 / self.scale - 1 / end.scale)
        return Camera(
            center: CGPoint(
                x: center.x + (end.center.x - center.x) * moved,
                y: center.y + (end.center.y - center.y) * moved),
            scale: scale)
    }
}
