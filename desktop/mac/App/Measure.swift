import AppKit
import Client
import Map

/// `Dwim --measure FOLDER [PICTURES]` moves over the map by itself, prints
/// how long its frames took, and quits. With a folder for them, it leaves
/// pictures of the map there.
@MainActor
final class Measure {
    private static var running: Measure?
    private static let started = CACurrentMediaTime()

    private let map: MapView
    private let project: Project
    private let pictures: String?
    private var link: CADisplayLink?
    private var frames: [CFTimeInterval] = []
    private var late = 0
    private var last: CFTimeInterval = 0
    private var from: CFTimeInterval = 0
    private var path: [Camera] = []
    private static let leg = 1.2

    static func run(in window: ProjectWindow, into pictures: String?) {
        _ = started
        window.onShown = { project in
            let shown = CACurrentMediaTime() - started
            print(String(format: "map on screen after %.2f s", shown))
            running = Measure(window.map, project, pictures)
            DispatchQueue.main.asyncAfter(deadline: .now() + 1) { running?.start() }
        }
    }

    private init(_ map: MapView, _ project: Project, _ pictures: String?) {
        self.map = map
        self.project = project
        self.pictures = pictures
    }

    /// Goes from all of the map into its largest parts, and to a file in
    /// each, and back out.
    private func start() {
        let all = map.camera
        path = [all]
        let largest = project.parts.sorted { $0.files.count > $1.files.count }.prefix(4)
        for part in largest {
            path.append(map.camera(showing: part.frame.rect, margin: 44))
            if let file = part.files.dropFirst(part.files.count / 2).first {
                path.append(
                    map.camera(showing: Geometry.frame(of: file, in: part), margin: 120))
            }
            path.append(all)
        }
        map.onFrame = { [weak self] in self?.frames.append($0) }
        link = map.displayLink(target: self, selector: #selector(step(_:)))
        link?.add(to: .main, forMode: .common)
    }

    @objc private func step(_ link: CADisplayLink) {
        if from == 0 { from = link.timestamp }
        if last > 0, link.timestamp - last > link.duration * 1.5 { late += 1 }
        last = link.timestamp
        let time = (link.timestamp - from) / Self.leg
        guard Int(time) < path.count - 1 else {
            link.invalidate()
            finish(link.duration)
            return
        }
        let part = time - time.rounded(.down)
        let eased = part * part * (3 - 2 * part)
        map.set(path[Int(time)].toward(path[Int(time) + 1], eased))
    }

    private func finish(_ duration: CFTimeInterval) {
        map.onFrame = nil
        let sorted = frames.sorted()
        let at = { (part: Double) in sorted[Int(Double(sorted.count - 1) * part)] * 1000 }
        let files = project.parts.reduce(0) { $0 + $1.files.count }
        print("\(project.parts.count) parts, \(files) files, \(frames.count) frames")
        print(
            String(
                format: "frame: half under %.1f ms, 99 of 100 under %.1f ms, slowest %.1f ms",
                at(0.5), at(0.99), at(1)))
        let slow = frames.filter { $0 > 0.008 }.count
        print(
            String(
                format: "over 8 ms: %d; display at %.0f a second, %d frames late", slow,
                1 / duration, late))
        if let pictures { picture(into: pictures) }
        NSApp.terminate(nil)
    }

    /// Pictures of all of the map, of a part, and of a file.
    private func picture(into folder: String) {
        let part = project.parts.max { $0.change?.added ?? 0 < $1.change?.added ?? 0 }
        var views = [("all", path[0])]
        if let part {
                views.append(("part", map.camera(showing: part.frame.rect, margin: 44)))
            if let file = part.files.first {
                views.append(
                    (
                        "file",
                        map.camera(showing: Geometry.frame(of: file, in: part), margin: 120)
                    ))
            }
        }
        for (name, camera) in views {
            map.set(camera)
            // Labels come some at a time.
            for _ in 0..<40 { map.draw() }
            CATransaction.flush()
            // The window as the system shows it is ready a moment later.
            RunLoop.main.run(until: .now + 0.3)
            guard let frame = map.window?.contentView?.superview,
                let bitmap = frame.bitmapImageRepForCachingDisplay(in: frame.bounds)
            else { continue }
            frame.cacheDisplay(in: frame.bounds, to: bitmap)
            try? bitmap.representation(using: .png, properties: [:])?
                .write(to: URL(filePath: folder).appending(path: "\(name).png"))
        }
    }
}

extension Part {
    fileprivate var change: Change? {
        let changes = files.compactMap(\.change)
        return changes.isEmpty ? nil : changes.reduce(Change(added: 0, removed: 0), +)
    }
}
