import AppKit

/// Colours by what they are for. No view names a colour itself.
public struct Theme: Sendable, Equatable {
    /// What a colour is for.
    public enum Role: String, CaseIterable, Sendable {
        case background, part, file, text, quiet, link, selected, changed, added, removed, agent
        case comment, string, keyword, number
        case newLink = "new_link"
        /// The links to what something uses, and from what uses it.
        case uses
        case usedBy = "used_by"
    }

    public let name: String
    /// Whether it is for dark windows, or `nil` if it is for both.
    public let dark: Bool?
    private let colors: [Role: NSColor]

    /// The system's own colours, which follow light, dark and contrast.
    public static let system = Theme(name: "System", dark: nil, colors: [:])

    public init(name: String, dark: Bool?, colors: [Role: NSColor]) {
        self.name = name
        self.dark = dark
        self.colors = colors
    }

    /// The colour for `role`; the system's, if the theme has none.
    public func color(_ role: Role) -> NSColor {
        colors[role] ?? Self.systemColor(role)
    }

    private static func systemColor(_ role: Role) -> NSColor {
        switch role {
        case .background: gray(light: 0.87, dark: 0.10)
        case .part: gray(light: 1, dark: 0.19)
        case .file: gray(light: 0.91, dark: 0.31)
        case .text: .labelColor
        case .quiet: .secondaryLabelColor
        case .link: .tertiaryLabelColor
        case .newLink: .systemPurple
        case .uses: .systemBlue
        case .usedBy: .systemOrange
        case .selected: .controlAccentColor
        case .agent: .systemOrange
        case .comment: .secondaryLabelColor
        case .string: .systemRed.blended(light: 0.2)
        case .keyword: .systemPink.blended(light: 0.25)
        case .number: .systemBlue.blended(light: 0.15)
        case .changed: .systemBlue.withAlphaComponent(0.36)
        case .added: .systemGreen.blended(light: 0.45)
        case .removed: .systemRed.blended(light: 0.2)
        }
    }
}

extension Theme {
    /// The system has no colours for a card on a window that can be told
    /// from it in the dark.
    private static func gray(light: CGFloat, dark: CGFloat) -> NSColor {
        NSColor(name: nil) { appearance in
            let isDark = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            return NSColor(white: isDark ? dark : light, alpha: 1)
        }
    }
}

extension NSColor {
    /// The colour with `light` of black in it when the window is light,
    /// where the system's own is too pale for small text.
    fileprivate func blended(light: CGFloat) -> NSColor {
        NSColor(name: nil) { appearance in
            let isDark = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            return isDark ? self : self.blended(withFraction: light, of: .black) ?? self
        }
    }

    /// The colour written `#rrggbb`.
    public convenience init?(hex: String) {
        guard hex.count == 7, hex.hasPrefix("#"), let value = UInt32(hex.dropFirst(), radix: 16)
        else { return nil }
        let part = { (shift: UInt32) in CGFloat((value >> shift) & 0xff) / 255 }
        self.init(srgbRed: part(16), green: part(8), blue: part(0), alpha: 1)
    }
}
