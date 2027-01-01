#if !PUBLISHED
import AppKit

/// A picture of the window a view is in, as it is on the screen. An app may
/// take one of its own windows without being allowed to record the screen.
@MainActor
enum Picture {
    private typealias Take =
        @convention(c) (CGRect, UInt32, UInt32, UInt32) ->
        Unmanaged<CGImage>?

    /// Swift no longer knows the function, which is there all the same: what
    /// has come in its place asks to record all of the screen.
    private static let take: Take? = {
        let all = UnsafeMutableRawPointer(bitPattern: -2)
        return dlsym(all, "CGWindowListCreateImage").map { unsafeBitCast($0, to: Take.self) }
    }()

    static func take(of view: NSView, to file: URL) {
        if let window = view.window { take(window.windowNumber, to: file) }
    }

    /// A picture of the menu of the app that is open.
    static func takeMenu(to file: URL) {
        let all = CGWindowListCopyWindowInfo(.optionOnScreenOnly, kCGNullWindowID) as? [[String: Any]]
        let menu = all?.first {
            $0[kCGWindowOwnerPID as String] as? Int32 == getpid()
                && $0[kCGWindowLayer as String] as? Int == Int(CGWindowLevelForKey(.popUpMenuWindow))
        }
        if let number = menu?[kCGWindowNumber as String] as? Int { take(number, to: file) }
    }

    private static func take(_ window: Int, to file: URL) {
        let only = CGWindowListOption.optionIncludingWindow.rawValue
        let sharp = CGWindowImageOption([.boundsIgnoreFraming, .bestResolution]).rawValue
        guard
            let image = take?(.null, only, UInt32(window), sharp)?
                .takeRetainedValue()
        else { return }
        let bitmap = NSBitmapImageRep(cgImage: image)
        try? bitmap.representation(using: .png, properties: [:])?.write(to: file)
    }
}

extension NSView {
    /// The texts that are in it, however deep.
    var texts: [NSTextView] {
        ((self as? NSTextView).map { [$0] } ?? []) + subviews.flatMap(\.texts)
    }
}
#endif
