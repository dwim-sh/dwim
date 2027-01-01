import AppKit

/// Text that is there to be read, and can be selected.
final class ReadingView: NSTextView {
    override func menu(for event: NSEvent) -> NSMenu? { selectionMenu(for: event) }
}

extension NSTextView {
    /// What can be done with the text that is selected, or with the word
    /// that is clicked: the same few things wherever there is text.
    /// Without `asking`, it cannot be asked about.
    func selectionMenu(for event: NSEvent, asking: Bool = true) -> NSMenu {
        choose(at: characterIndexForInsertion(at: convert(event.locationInWindow, from: nil)))
        let text = (string as NSString).substring(with: selectedRange())
        let menu = NSMenu()
        // The system would add its own to a menu of text.
        menu.allowsContextMenuPlugIns = false
        // For this text, whichever has the keyboard.
        func add(_ title: String, _ action: Selector, _ key: String) {
            menu.addItem(withTitle: title, action: action, keyEquivalent: key).target = self
        }
        if text.isEmpty {
            add("Select All", #selector(selectAll(_:)), "a")
        } else {
            add("Copy", #selector(copy(_:)), "c")
            if asking { menu.addItem(question(about: text)) }
        }
        if isEditable {
            menu.addItem(.separator())
            if !text.isEmpty { add("Cut", #selector(cut(_:)), "x") }
            add("Paste", #selector(paste(_:)), "v")
        }
        return menu
    }

    private func question(about text: String) -> NSMenuItem {
        let item = NSMenuItem(
            title: "Ask About This", action: #selector(MainWindow.askAbout(_:)), keyEquivalent: "")
        item.target = window?.delegate
        item.image = NSImage(systemSymbolName: "text.bubble", accessibilityDescription: nil)
        item.representedObject = text
        return item
    }

    /// Selects the word at `place`, unless that is in what is selected.
    private func choose(at place: Int) {
        let selected = selectedRange()
        if selected.length > 0, place >= selected.location, place <= NSMaxRange(selected) { return }
        let word = selectionRange(
            forProposedRange: NSRange(location: place, length: 0), granularity: .selectByWord)
        let text = (string as NSString).substring(with: word)
        let blank = text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        setSelectedRange(blank ? NSRange(location: place, length: 0) : word)
    }
}
