import AppKit
import Client
import Code
import Map
import Observation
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

    private var current: Theme {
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
