import AppKit
import Client

/// `Dwim --rehearse FOLDER TEXT PICTURES [keep]` asks the agent for `TEXT`
/// as a user would, for several things at once if ` || ` is between them, leaves a picture of the window every second in the
/// folder for them, or none if that is `-`, keeps the changes or discards
/// them, and quits. Pictures take more time than all the rest.
@MainActor
final class Rehearsal {
    private static var running: Rehearsal?
    private let window: ProjectWindow
    private let pictures: URL?
    private let keep: Bool
    private var count = 0
    private var closing = false
    private var looked = 0

    static func run(in window: ProjectWindow, _ arguments: [String]) {
        guard arguments.count > 1 else { return }
        window.onShown = { _ in
            let rehearsal = Rehearsal(
                window, into: arguments[1] == "-" ? nil : URL(filePath: arguments[1]),
                keep: arguments.dropFirst(2).first == "keep")
            running = rehearsal
            for text in arguments[0].components(separatedBy: " || ") {
                window.works.new()
                window.works.shown.draft = text
                window.works.prepare()
                rehearsal.look()
                window.works.ask()
            }
            Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in
                MainActor.assumeIsolated { rehearsal.step() }
            }
        }
    }

    private init(_ window: ProjectWindow, into pictures: URL?, keep: Bool) {
        self.window = window
        self.pictures = pictures
        self.keep = keep
    }

    private func step() {
        look()
        guard !window.works.isWorking else { return }
        switch window.works.shown.phase {
        case .working: break
        // Looks into what changed most first.
        case .waiting where looked < 4:
            looked += 1
            if looked == 1 { enter() }
        case .waiting where !closing:
            closing = true
            if keep { window.works.keep() } else { window.works.discard(window.works.shown) }
        // It is being kept.
        case .waiting where window.works.shown.problem == nil: break
        case .none where !window.works.all.isEmpty:
            (looked, closing) = (0, false)
            window.map.showAll(nil)
            window.works.show(window.works.all[0])
        case .waiting, .none:
            NSApp.terminate(nil)
        }
    }

    private func enter() {
        let files = window.map.project?.parts.flatMap(\.files) ?? []
        let most = files.max { $0.change?.added ?? -1 < $1.change?.added ?? -1 }
        if let most, most.change != nil { window.map.go(to: most.id) }
    }

    private func look() {
        if let pictures {
            Picture.take(of: window.map, with: window.list.flatMap(Picture.table), to: pictures.appending(path: "\(100 + count).png"))
        }
        count += 1
        for work in window.works.all {
            print(count, work.phase, work.now, work.changed.files, work.problem ?? "")
        }
    }
}

/// A picture of the window a view is in.
@MainActor
enum Picture {
    /// The table in `view`, which is what of a list can be drawn.
    static func table(in view: NSView) -> NSView? {
        view as? NSTableView ?? view.subviews.lazy.compactMap(table).first
    }

    /// The glass that a sidebar is on comes out white, so it is drawn again
    /// from `side` alone.
    static func take(of view: NSView, with side: NSView? = nil, to file: URL) {
        guard let frame = view.window?.contentView?.superview,
            let bitmap = frame.bitmapImageRepForCachingDisplay(in: frame.bounds)
        else { return }
        frame.cacheDisplay(in: frame.bounds, to: bitmap)
        if let side, side.window != nil,
            let list = side.bitmapImageRepForCachingDisplay(in: side.bounds)
        {
            side.effectiveAppearance.performAsCurrentDrawingAppearance {
                side.cacheDisplay(in: side.bounds, to: list)
            }
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
            var place = side.convert(side.bounds, to: frame)
            if frame.isFlipped { place.origin.y = frame.bounds.height - place.maxY }
            side.effectiveAppearance.performAsCurrentDrawingAppearance {
                NSColor.windowBackgroundColor.setFill()
                place.fill()
            }
            list.draw(in: place, from: .zero, operation: .sourceOver, fraction: 1,
                respectFlipped: false, hints: nil)
            NSGraphicsContext.restoreGraphicsState()
        }
        try? bitmap.representation(using: .png, properties: [:])?.write(to: file)
    }
}
