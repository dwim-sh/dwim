import AppKit
import Client

/// `Dwim --rehearse FOLDER TEXT PICTURES [keep]` asks the agent for `TEXT`
/// as a user would, leaves a picture of the window every second in the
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

    static func run(in window: ProjectWindow, _ arguments: [String]) {
        guard arguments.count > 1 else { return }
        window.onShown = { _ in
            let rehearsal = Rehearsal(
                window, into: arguments[1] == "-" ? nil : URL(filePath: arguments[1]),
                keep: arguments.dropFirst(2).first == "keep")
            running = rehearsal
            window.work.draft = arguments[0]
            window.work.prepare()
            rehearsal.look()
            window.work.ask()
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
        switch window.work.phase {
        case .working: break
        case .waiting where !closing:
            closing = true
            if keep { window.work.keep() } else { window.work.discard() }
        case .waiting, .none:
            NSApp.terminate(nil)
        }
    }

    private func look() {
        if let pictures {
            Picture.take(of: window.map, to: pictures.appending(path: "\(100 + count).png"))
        }
        count += 1
        print(count, window.work.phase, window.work.now, window.work.problem ?? "")
    }
}

/// A picture of the window a view is in.
@MainActor
enum Picture {
    static func take(of view: NSView, to file: URL) {
        guard let frame = view.window?.contentView?.superview,
            let bitmap = frame.bitmapImageRepForCachingDisplay(in: frame.bounds)
        else { return }
        frame.cacheDisplay(in: frame.bounds, to: bitmap)
        try? bitmap.representation(using: .png, properties: [:])?.write(to: file)
    }
}
