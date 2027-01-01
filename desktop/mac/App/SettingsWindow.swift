import AppKit
import SwiftUI

/// The settings, in a window of their own.
@MainActor
final class SettingsWindow {
    private let window: NSWindow

    init(appearance: Appearance, setup: ModelSetup) {
        window = NSWindow(
            contentViewController: NSHostingController(
                rootView: Settings(appearance: appearance, setup: setup)))
        window.title = "Settings"
        window.styleMask = [.titled, .closable]
        window.isReleasedWhenClosed = false
    }

    func show() {
        if !window.isVisible { window.center() }
        window.makeKeyAndOrderFront(nil)
    }
}

extension NSApplication {
    /// Shows the settings, where a model is set up.
    func showSettings() {
        sendAction(#selector(AppDelegate.showSettings(_:)), to: nil, from: nil)
    }
}

private struct Settings: View {
    @Bindable var appearance: Appearance
    let setup: ModelSetup

    var body: some View {
        Form {
            ModelForm(setup: setup)
            Section {
                picker("Light theme", $appearance.light, dark: false)
                picker("Dark theme", $appearance.dark, dark: true)
            } header: {
                Text("Appearance")
            } footer: {
                Text("Dwim uses the one that matches your Mac’s appearance.")
                    .foregroundStyle(.secondary)
            }
        }
        .formStyle(.grouped)
        .frame(width: 510, height: 560)
    }

    private func picker(_ title: String, _ name: Binding<String>, dark: Bool) -> some View {
        Picker(title, selection: name) {
            ForEach(appearance.choices(dark: dark), id: \.name) { Text($0.name).tag($0.name) }
        }
    }
}
