import AppKit
import SwiftUI

/// The settings, in a window of their own.
@MainActor
final class SettingsWindow {
    private let window: NSWindow

    init(appearance: Appearance) {
        window = NSWindow(
            contentViewController: NSHostingController(rootView: Settings(appearance: appearance)))
        window.title = "Settings"
        window.styleMask = [.titled, .closable]
        window.isReleasedWhenClosed = false
    }

    func show() {
        if !window.isVisible { window.center() }
        window.makeKeyAndOrderFront(nil)
    }
}

private struct Settings: View {
    @Bindable var appearance: Appearance

    var body: some View {
        Form {
            Section {
                picker("Light theme", $appearance.light, dark: false)
                picker("Dark theme", $appearance.dark, dark: true)
            } footer: {
                Text("The map uses the one that matches your Mac’s appearance.")
                    .foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .frame(width: 420)
        .fixedSize()
    }

    private func picker(_ title: String, _ name: Binding<String>, dark: Bool) -> some View {
        Picker(title, selection: name) {
            ForEach(appearance.choices(dark: dark), id: \.name) { Text($0.name).tag($0.name) }
        }
    }
}
