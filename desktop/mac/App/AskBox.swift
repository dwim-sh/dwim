import SwiftUI

/// Where the user says what they want.
struct AskBox: View {
    let works: Works
    /// Gives the keyboard back to what is behind it.
    let leave: () -> Void
    /// How often the box was clicked beside its text.
    @State private var clicks = 0

    private var work: Work { works.shown }

    var body: some View {
        HStack(alignment: .bottom, spacing: 10) {
            VStack(alignment: .leading, spacing: 6) {
                if let about = work.about {
                    HStack(spacing: 6) {
                        Label(about, systemImage: "scope")
                            .lineLimit(1)
                            .truncationMode(.head)
                            .help(about)
                        Button("Remove Context", systemImage: "xmark.circle.fill") { work.about = nil }
                            .buttonStyle(.plain)
                            .labelStyle(.iconOnly)
                            .help("Remove from this request")
                    }
                    .font(.callout)
                    .foregroundStyle(.secondary)
                }
                if works.needsSetup() {
                    Button("Set up a model…", systemImage: "cpu", action: NSApp.showSettings)
                        .buttonStyle(.plain)
                }
                WritingField(
                    prompt: prompt, text: Bindable(work).draft,
                    calls: works.calls + clicks, send: send, leave: leave
                )
                .onChange(of: work.draft) { works.prepare() }
            }
            .frame(minHeight: 28)
            action
        }
        .modifier(WritingSurface())
        .onTapGesture { clicks += 1 }
    }

    /// Sends what is written, or stops the agent while it works.
    @ViewBuilder private var action: some View {
        if work.phase.isWorking {
            RoundButton(
                label: "Stop", symbol: "stop.circle.fill",
                help: "Stop. What is done so far stays out of your project (⌘.)",
                isOn: work.canStop, action: works.stop)
        } else {
            RoundButton(
                label: "Send", symbol: "arrow.up.circle.fill", help: "Send (↩)",
                isOn: work.canAsk, action: send)
        }
    }

    private func send() {
        if works.needsSetup() {
            NSApp.showSettings()
        } else {
            works.ask()
        }
    }

    private var prompt: String {
        switch work.phase {
        case .blank:
            work.overview?.count == 0
                ? "Describe what to build" : "What do you want to change or see?"
        case .working, .stopping: "Write what comes next"
        case .waiting, .deleting: work.result == nil ? "Ask for more" : "Or say it in words"
        }
    }
}

private struct RoundButton: View {
    let label: String
    let symbol: String
    let help: String
    let isOn: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol).resizable().frame(width: 26, height: 26)
        }
        .buttonStyle(.plain)
        .foregroundStyle(isOn ? Color.accentColor : Color.secondary.opacity(0.5))
        .disabled(!isOn)
        .help(help)
        .accessibilityLabel(label)
    }
}
