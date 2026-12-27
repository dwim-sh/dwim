import SwiftUI

/// Where the user says what they want.
struct AskBox: View {
    let works: Works
    /// Gives the keyboard back to what is behind it.
    let leave: () -> Void
    @FocusState private var writing: Bool

    private var work: Work { works.shown }

    var body: some View {
        HStack(alignment: .bottom, spacing: 10) {
            VStack(alignment: .leading, spacing: 6) {
                if let about = works.about {
                    Label(about, systemImage: "scope")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.head)
                }
                TextField(prompt, text: Bindable(work).draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 15))
                    .lineLimit(1...12)
                    .focused($writing)
                    .onSubmit(works.ask)
                    .onKeyPress(keys: [.return], phases: .down) { key in
                        guard key.modifiers.contains(.shift) else { return .ignored }
                        NSApp.sendAction(
                            #selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)), to: nil,
                            from: nil)
                        return .handled
                    }
                    .onExitCommand(perform: leave)
                    .onChange(of: work.draft) { works.prepare() }
            }
            .frame(minHeight: 28)
            Button(action: works.ask) {
                Image(systemName: "arrow.up.circle.fill")
                    .resizable()
                    .frame(width: 26, height: 26)
            }
            .buttonStyle(.plain)
            .foregroundStyle(work.canAsk ? Color.accentColor : Color.secondary.opacity(0.5))
            .disabled(!work.canAsk)
            .accessibilityLabel("Send")
        }
        .padding(EdgeInsets(top: 12, leading: 16, bottom: 12, trailing: 12))
        .contentShape(Rectangle())
        .onTapGesture { writing = true }
        .background(.regularMaterial, in: shape)
        .overlay(shape.strokeBorder(.separator))
        .onChange(of: works.calls, initial: true) { old, new in
            if new > 0 { writing = true }
        }
    }

    private var shape: some InsettableShape {
        RoundedRectangle(cornerRadius: 14, style: .continuous)
    }

    private var prompt: String {
        switch work.phase {
        case .none: "What do you want to change or know?"
        case .working: "Write what comes next"
        case .waiting: "Ask for more"
        }
    }
}
