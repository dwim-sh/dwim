import AppKit
import Client
import Map
import Observation
import Theme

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
    @ObservationIgnored private var maps: [Weak] = []
    @ObservationIgnored private var watch: NSKeyValueObservation?

    private struct Weak { weak var map: MapView? }

    init(core: Core) {
        let kept = UserDefaults.standard
        light = kept.string(forKey: "lightTheme") ?? Theme.system.name
        dark = kept.string(forKey: "darkTheme") ?? Theme.system.name
        watch = NSApp.observe(\.effectiveAppearance) { [weak self] _, _ in
            Task { @MainActor in self?.apply() }
        }
        Task {
            if let themes = try? await core.themes() {
                self.themes = themes
                apply()
            }
        }
    }

    /// The themes that can be chosen for a dark, or a light, window.
    func choices(dark: Bool) -> [Theme] {
        themes.filter { $0.dark == nil || $0.dark == dark }
    }

    /// Keeps `map` in the theme that is chosen.
    func follow(_ map: MapView) {
        maps.removeAll { $0.map == nil }
        maps.append(Weak(map: map))
        map.use(current)
    }

    private var current: Theme {
        let isDark = NSApp.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
        let name = isDark ? dark : light
        return choices(dark: isDark).first { $0.name == name } ?? .system
    }

    private func apply() {
        maps.forEach { $0.map?.use(current) }
    }

    private func keep(_ name: String, _ key: String) {
        UserDefaults.standard.set(name, forKey: key)
        apply()
    }
}
