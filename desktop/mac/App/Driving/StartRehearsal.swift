#if !PUBLISHED
import AppKit

/// `Dwim --rehearse-start PICTURES KEYS FOLDER…` goes through Welcome with
/// the folders as the recent projects, as the keyboard does: each of the
/// `KEYS` between commas is `down`, `up`, `return`, `home` for Welcome,
/// `new` for New Request, `map` to toggle the map, `light` or `dark`,
/// `select WORDS` in the prompt, a size like `560x400` for the window, or text to
/// type; `change` goes to the next change and `escape` back, and
/// `wheel` scrolls down with the pointer in the middle. `menu WORDS` opens
/// the menu of those words, of which the picture is, and `ask WORDS` chooses
/// to ask about them. It leaves a picture after each one, and quits.
@MainActor
enum StartRehearsal {
    static func run(in window: NSWindow, _ arguments: [String]) {
        guard arguments.count > 1, let view = window.contentView else { return }
        let pictures = URL(filePath: arguments[0])
        Task {
            var count = 100
            keys: for key in [""] + arguments[1].components(separatedBy: ",") {
                switch key {
                case "": break
                case "down": press("\u{F701}", 125, in: window)
                case "up": press("\u{F700}", 126, in: window)
                case "return": press("\r", 36, in: window)
                case "home": NSApp.sendAction(#selector(AppDelegate.showWelcome(_:)), to: nil, from: nil)
                case "new": (window.delegate as? MainWindow)?.newWork(nil)
                case "map": (window.delegate as? MainWindow)?.toggleMap(nil)
                case let words where words.hasPrefix("select "):
                    if let field = window.firstResponder as? WritingView {
                        let range = (field.string as NSString).range(of: String(words.dropFirst(7)))
                        if range.location != NSNotFound { field.setSelectedRange(range) }
                    }
                case "change":
                    NSApp.sendAction(#selector(MainWindow.nextChange(_:)), to: nil, from: nil)
                case "wheel": wheel(in: window)
                case let words where words.hasPrefix("menu "):
                    let file = pictures.appending(path: "\(count).png")
                    menu(of: String(words.dropFirst(5)), in: view, to: file)
                    count += 1
                    continue keys
                case let words where words.hasPrefix("ask "):
                    menu(of: String(words.dropFirst(4)), in: view, to: nil)
                case "escape": press("\u{1B}", 53, in: window)
                case "light": NSApp.appearance = NSAppearance(named: .aqua)
                case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
                case let size where size.wholeMatch(of: /\d+x\d+/) != nil:
                    let sides = size.split(separator: "x").compactMap { Double($0) }
                    window.setFrame(
                        CGRect(
                            origin: window.frame.origin, size: CGSize(width: sides[0], height: sides[1])),
                        display: true)
                default: for letter in key { press(String(letter), 0, in: window) }
                }
                try? await Task.sleep(for: .seconds(1.5))
                Picture.take(of: view, to: pictures.appending(path: "\(count).png"))
                print(
                    count, key, window.title, window.firstResponder.map { "\(type(of: $0))" } ?? "nobody")
                count += 1
            }
            NSApp.terminate(nil)
        }
    }

    /// The menu whose picture is to be taken.
    private static var open: NSMenu?

    /// Selects `words` and opens their menu for a second, or chooses to ask.
    private static func menu(of words: String, in view: NSView, to file: URL?) {
        let found = view.texts.first { !($0 is WritingView) && $0.string.contains(words) }
        guard let found, let window = view.window else { return print("nowhere:", words) }
        let range = (found.string as NSString).range(of: words)
        window.makeFirstResponder(found)
        found.setSelectedRange(range)
        let rect = window.convertFromScreen(found.firstRect(forCharacterRange: range, actualRange: nil))
        guard
            let event = NSEvent.mouseEvent(
                with: .rightMouseDown, location: CGPoint(x: rect.midX, y: rect.midY),
                modifierFlags: [], timestamp: 0, windowNumber: window.windowNumber, context: nil,
                eventNumber: 0, clickCount: 1, pressure: 1),
            let menu = found.menu(for: event)
        else { return }
        print("menu:", menu.items.map(\.title), "selected:", found.selectedRange() == range)
        guard let file else {
            return menu.performActionForItem(at: menu.indexOfItem(withTitle: "Ask About This"))
        }
        open = menu
        let timer = Timer(timeInterval: 1, repeats: false) { _ in
            MainActor.assumeIsolated {
                Picture.takeMenu(to: file)
                open?.cancelTracking()
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        NSMenu.popUpContextMenu(menu, with: event, for: found)
    }

    private static func wheel(in window: NSWindow) {
        guard let screen = NSScreen.screens.first,
            let event = CGEvent(
                scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1, wheel1: -240, wheel2: 0,
                wheel3: 0)
        else { return }
        // What the event has is counted from the top of the screen.
        event.location = CGPoint(x: window.frame.midX, y: screen.frame.maxY - window.frame.midY)
        NSEvent(cgEvent: event).map(window.sendEvent)
    }

    private static func press(_ text: String, _ code: UInt16, in window: NSWindow) {
        for type in [NSEvent.EventType.keyDown, .keyUp] {
            let event = NSEvent.keyEvent(
                with: type, location: .zero, modifierFlags: [], timestamp: 0,
                windowNumber: window.windowNumber, context: nil, characters: text,
                charactersIgnoringModifiers: text, isARepeat: false, keyCode: code)
            if let event { window.sendEvent(event) }
        }
    }
}
#endif
