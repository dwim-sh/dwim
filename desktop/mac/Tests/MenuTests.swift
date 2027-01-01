import AppKit
import Testing

@testable import Dwim

/// A text in a window, and a click with the other button on `word` in it.
@MainActor
private func click(_ word: String, in string: String, selecting: String? = nil)
    throws -> (NSTextView, NSMenu)
{
    let text = ReadingView(usingTextLayoutManager: false)
    text.frame = CGRect(x: 0, y: 0, width: 400, height: 100)
    text.string = string
    let window = NSWindow(
        contentRect: text.frame, styleMask: .borderless, backing: .buffered, defer: true)
    window.isReleasedWhenClosed = false
    window.contentView?.addSubview(text)
    if let selecting { text.setSelectedRange((string as NSString).range(of: selecting)) }
    let layout = try #require(text.layoutManager)
    let container = try #require(text.textContainer)
    let place = layout.boundingRect(
        forGlyphRange: (string as NSString).range(of: word), in: container)
    let event = try #require(
        NSEvent.mouseEvent(
            with: .rightMouseDown,
            location: text.convert(CGPoint(x: place.midX, y: place.midY), to: nil),
            modifierFlags: [], timestamp: 0, windowNumber: 0, context: nil, eventNumber: 0,
            clickCount: 1, pressure: 1))
    return (text, try #require(text.menu(for: event)))
}

@MainActor
private func asked(_ menu: NSMenu) -> String? {
    menu.items.compactMap { $0.representedObject as? String }.first
}

@MainActor
@Test func theMenuIsOfWhatIsSelectedOrOfTheWordThatIsClicked() throws {
    let (kept, one) = try click("total", in: "the grand total is 7", selecting: "grand total")
    #expect(asked(one) == "grand total")
    #expect(kept.selectedRange().length == 11)
    let (_, other) = try click("total", in: "the grand total is 7", selecting: "the")
    #expect(asked(other) == "total")
}

@MainActor
@Test func whatIsAskedAboutIsPutAfterWhatWasWritten() {
    let works = Works { _ in }
    works.quote(" Total: 7\n")
    #expect(works.shown.draft == "“Total: 7” ")
    works.shown.draft = "Why"
    works.quote("a\nb")
    #expect(works.shown.draft == "Why\n> a\n> b\n")
    works.quote("  ")
    #expect(works.shown.draft == "Why\n> a\n> b\n")
}

/// Letters that come after the box is called go behind what is in it.
@MainActor
@Test func theBoxThatIsCalledHasTheCursorAtTheEnd() {
    let box = WritingView(usingTextLayoutManager: false)
    box.setUp()
    box.show("“Total: 7” ", .system)
    // Called before it is in a window, as when a project opens.
    box.call()
    let window = NSWindow(
        contentRect: CGRect(x: 0, y: 0, width: 300, height: 80), styleMask: .titled,
        backing: .buffered, defer: true)
    window.isReleasedWhenClosed = false
    window.contentView?.addSubview(box)
    #expect(window.firstResponder === box)
    box.insertText("why?", replacementRange: box.selectedRange())
    #expect(box.string == "“Total: 7” why?")
}

@MainActor
@Test func theMenuIsForItsOwnTextWhicheverHasTheKeyboard() throws {
    let (text, menu) = try click("total", in: "the grand total is 7")
    let copy = try #require(menu.item(withTitle: "Copy"))
    #expect(copy.target === text)
}
