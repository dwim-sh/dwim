import SwiftUI

struct Welcome: View {
    let setup: ModelSetup

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("Welcome to Dwim").font(.largeTitle.bold())
            Text("Choose where the agent runs. Then try changing a program by typing over its output.")
                .font(.title3).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            VStack(spacing: 0) {
                Button {
                    NSApp.sendAction(#selector(AppDelegate.showSettings(_:)), to: nil, from: nil)
                } label: {
                    row("cpu", setup.busy ? setup.progress : setup.summary,
                        "Run on this Mac, connect a server or enter an API key.")
                }
                Divider()
                Button {
                    NSApp.sendAction(#selector(AppDelegate.tryExample(_:)), to: nil, from: nil)
                } label: {
                    row("terminal", "Try a greeting", "Ask the agent to show “Hello, world!” Then replace “world” with your name.")
                }
                .disabled(setup.status?.first != false || setup.busy)
                Divider()
                Button {
                    NSApp.sendAction(#selector(AppDelegate.openProject(_:)), to: nil, from: nil)
                } label: {
                    row("folder", "Open a project…", "Explore the map even before you set up a model.")
                }
            }
            .buttonStyle(.plain)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
        }
        .frame(maxWidth: 440)
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func row(_ icon: String, _ title: String, _ detail: String) -> some View {
        HStack(spacing: 14) {
            Image(systemName: icon).font(.title2).foregroundStyle(Color.accentColor).frame(width: 26)
            VStack(alignment: .leading, spacing: 4) {
                Text(title).font(.headline).lineLimit(1).truncationMode(.middle)
                Text(detail).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            Image(systemName: "chevron.right").foregroundStyle(.tertiary)
        }
        .padding(14)
        .contentShape(Rectangle())
    }
}
