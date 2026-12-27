import AppKit
import Client

/// `Dwim --rehearse FOLDER TEXT PICTURES [keep]` asks the agent for `TEXT`
/// as a user would, for several things at once if ` || ` is between them,
/// leaves a picture of the window every second in the folder for them, or
/// none if that is `-`, keeps the changes or discards them, and quits.
@MainActor
final class Rehearsal {
    private static var running: Rehearsal?
    private let window: ProjectPane
    private let pictures: URL?
    private let keep: Bool
    private var count = 0
    private var closing = false
    private var looked = 0

    static func run(in window: ProjectPane, _ arguments: [String]) {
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

    private init(_ window: ProjectPane, into pictures: URL?, keep: Bool) {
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
            Picture.take(of: window.map, to: pictures.appending(path: "\(100 + count).png"))
        }
        count += 1
        for work in window.works.all {
            print(count, work.phase, work.now, work.changed.files, work.problem ?? "")
        }
    }
}

/// A picture of the window a view is in, as it is on the screen. An app may
/// take one of its own windows without being allowed to record the screen.
@MainActor
enum Picture {
    private typealias Take = @convention(c) (CGRect, UInt32, UInt32, UInt32) ->
        Unmanaged<CGImage>?

    /// Swift no longer knows the function, which is there all the same: what
    /// has come in its place asks to record all of the screen.
    private static let take: Take? = {
        let all = UnsafeMutableRawPointer(bitPattern: -2)
        return dlsym(all, "CGWindowListCreateImage").map { unsafeBitCast($0, to: Take.self) }
    }()

    static func take(of view: NSView, to file: URL) {
        guard let window = view.window else { return }
        let only = CGWindowListOption.optionIncludingWindow.rawValue
        let sharp = CGWindowImageOption([.boundsIgnoreFraming, .bestResolution]).rawValue
        guard
            let image = take?(.null, only, UInt32(window.windowNumber), sharp)?
                .takeRetainedValue()
        else { return }
        let bitmap = NSBitmapImageRep(cgImage: image)
        try? bitmap.representation(using: .png, properties: [:])?.write(to: file)
    }
}
