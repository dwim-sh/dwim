import AppKit
import Client
import Code
import Map
import Observation
import SwiftUI
import Theme

/// What can be drawn in any theme.
@MainActor
protocol Themed: AnyObject {
    func use(_ theme: Theme)
}

extension MapView: Themed {}
extension CodeCard: Themed {}

/// The themes, and which one is used when the Mac is light and dark.
@MainActor @Observable
final class Appearance {
    private(set) var themes: [Theme] = [.system]
    var light: String {
        didSet { keep(light, "lightTheme") }
    }
    var dark: String {
        didSet { keep(dark, "darkTheme") }
    }
    @ObservationIgnored private var views: [Weak] = []
    @ObservationIgnored private var watch: NSKeyValueObservation?

    private struct Weak { weak var view: (any Themed)? }

    init(core: Core) {
        let kept = UserDefaults.standard
        light = kept.string(forKey: "lightTheme") ?? Theme.system.name
        dark = kept.string(forKey: "darkTheme") ?? Theme.system.name
        watch = NSApp.observe(\.effectiveAppearance) { [weak self] _, _ in
            Task { @MainActor in self?.apply() }
        }
        Task {
            themes = await core.themes()
            apply()
        }
    }

    /// The themes that can be chosen for a dark, or a light, window.
    func choices(dark: Bool) -> [Theme] {
        themes.filter { $0.dark == nil || $0.dark == dark }
    }

    /// Keeps `view` in the theme that is chosen.
    func follow(_ view: any Themed) {
        views.removeAll { $0.view == nil }
        views.append(Weak(view: view))
        view.use(current)
    }

    var current: Theme {
        let isDark = NSApp.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
        let name = isDark ? dark : light
        return choices(dark: isDark).first { $0.name == name } ?? .system
    }

    private func apply() {
        views.forEach { $0.view?.use(current) }
    }

    private func keep(_ name: String, _ key: String) {
        UserDefaults.standard.set(name, forKey: key)
        apply()
    }
}

extension Theme {
    /// What a page of text is on: the system's own window colour, unless
    /// the theme has one.
    var page: NSColor { self == .system ? .windowBackgroundColor : color(.background) }

    /// The colour for `role`, to draw with in SwiftUI.
    func tint(_ role: Role) -> Color { Color(nsColor: color(role)) }
}

extension EnvironmentValues {
    /// The colours to draw in.
    var theme: Theme {
        get { self[ThemeKey.self] }
        set { self[ThemeKey.self] = newValue }
    }
}

private struct ThemeKey: EnvironmentKey {
    static let defaultValue = Theme.system
}

/// Draws a view in the colours of the theme that is used.
struct ThemedColors: ViewModifier {
    let appearance: Appearance
    /// The colours change with the Mac's appearance.
    @Environment(\.colorScheme) private var scheme

    func body(content: Content) -> some View {
        content.environment(\.theme, appearance.current)
    }
}

/// Draws a view as a page of the window: its text, buttons and what they
/// are on have the colours of the theme.
struct ThemedPage: ViewModifier {
    let appearance: Appearance

    func body(content: Content) -> some View {
        content.modifier(PageColors()).modifier(ThemedColors(appearance: appearance))
    }
}

private struct PageColors: ViewModifier {
    @Environment(\.theme) private var theme

    func body(content: Content) -> some View {
        content
            .foregroundStyle(theme.tint(.text), theme.tint(.quiet), theme.tint(.quiet).opacity(0.7))
            .background(Color(nsColor: theme.page).ignoresSafeArea())
            .buttonStyle(ThemedButton())
    }
}

/// A button in the colours of the theme; the main one is filled.
struct ThemedButton: ButtonStyle {
    var main = false
    @Environment(\.theme) private var theme
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        let shape = RoundedRectangle(cornerRadius: 7, style: .continuous)
        configuration.label
            .foregroundStyle(theme.tint(main ? .background : .text))
            .fontWeight(main ? .semibold : .regular)
            .padding(EdgeInsets(top: 5, leading: 12, bottom: 5, trailing: 12))
            .background(theme.tint(main ? .selected : .file), in: shape)
            .overlay(shape.strokeBorder(theme.tint(.link).opacity(main ? 0 : 0.5)))
            .opacity(!enabled ? 0.4 : configuration.isPressed ? 0.7 : 1)
            .contentShape(shape)
    }
}
