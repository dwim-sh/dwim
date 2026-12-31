import SwiftUI

/// The postcard is a preview. Only the program running in the work can
/// tell us whether the agent actually made it print this greeting.
struct Greeting {
    enum Time: String, CaseIterable {
        case morning = "Morning", evening = "Evening", night = "Night"

        var icon: String {
            switch self {
            case .morning: "sun.max.fill"
            case .evening: "sunset.fill"
            case .night: "moon.stars.fill"
            }
        }
    }

    var time = Time.morning
    var name = ""
    var output: String {
        let who = name.trimmingCharacters(in: .whitespacesAndNewlines)
        return "Good \(time.rawValue.lowercased()), \(who.isEmpty ? "world" : who)!"
    }

    var request: String {
        """
        \(time.rawValue) greeting
        Change say.sh to print exactly this line of plain text: \(output.debugDescription).
        Show the result using `sh say.sh`.
        """
    }
}

struct Welcome: View {
    let setup: ModelSetup
    let start: (Greeting) -> Void
    @State private var greeting = Greeting()
    @FocusState private var editing: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var ready: Bool { setup.status?.first == false }

    var body: some View {
        GeometryReader { area in
            let compact = area.size.height < 570
            ScrollView {
                VStack(alignment: .leading, spacing: compact ? 12 : 22) {
                    HStack {
                        Text("Welcome to Dwim")
                            .font(.system(size: compact ? 23 : 29, weight: .semibold, design: .rounded))
                            .lineLimit(1).minimumScaleFactor(0.7)
                        Spacer()
                        Button("Open Project…", systemImage: "folder") {
                            NSApp.sendAction(#selector(AppDelegate.openProject(_:)), to: nil, from: nil)
                        }
                        .controlSize(.large)
                        .help("Open a folder with your code (⌘O)")
                    }
                    VStack(spacing: 0) {
                        scene(compact: compact).frame(height: min(206, max(94, area.size.height - 324)))
                        controls(compact: compact).padding(compact ? 14 : 22)
                    }
                    .background(.background, in: shape)
                    .clipShape(shape)
                    .overlay(shape.strokeBorder(.primary.opacity(0.09)))
                    .shadow(color: .black.opacity(0.08), radius: 16, y: 6)
                    model
                }
                .frame(maxWidth: 612)
                .padding(.horizontal, 24)
                .padding(.vertical, compact ? 14 : 32)
                .frame(maxWidth: .infinity, minHeight: area.size.height)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var shape: RoundedRectangle { RoundedRectangle(cornerRadius: 20, style: .continuous) }

    private func scene(compact: Bool) -> some View {
        ZStack(alignment: .bottomLeading) {
            Landscape(time: greeting.time)
                .id(greeting.time)
                .transition(.opacity)
            VStack(alignment: .leading, spacing: 6) {
                if !compact { Text("OUTPUT PREVIEW").font(.caption.bold()).tracking(1.4).opacity(0.8) }
                Text(greeting.output)
                    .font(.system(size: compact ? 26 : 34, weight: .medium, design: .serif))
                    .lineLimit(1).minimumScaleFactor(0.56)
            }
            .foregroundStyle(.white)
            .shadow(color: .black.opacity(0.35), radius: 4, y: 1)
            .padding(compact ? 14 : 24)
        }
        .animation(reduceMotion ? nil : .easeInOut(duration: 0.35), value: greeting.time)
    }

    private func controls(compact: Bool) -> some View {
        VStack(alignment: .leading, spacing: compact ? 9 : 15) {
            if !compact { Text("Make your first change").font(.title2.weight(.semibold)) }
            Text(compact ? "Pick a time and a name to change what the program prints." :
                "The program prints “Hello, world!” Pick a time and enter your name. Dwim will change the code to match your preview.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 14) { times.fixedSize(); field.frame(minWidth: 140) }
                VStack(spacing: 12) { times; field }
            }
            Divider()
            HStack {
                Label("Works in a separate copy", systemImage: "square.on.square")
                    .font(.callout).foregroundStyle(.secondary)
                Spacer()
                Button {
                    if ready { start(greeting) } else { settings() }
                } label: {
                    Label(ready ? "Apply with Dwim" : "Set Up a Model…",
                          systemImage: ready ? "arrow.right" : "cpu")
                }
                .controlSize(.large).buttonStyle(.borderedProminent)
                .disabled(setup.busy)
            }
        }
    }

    private var times: some View {
        Picker("Time of day", selection: $greeting.time) {
            ForEach(Greeting.Time.allCases, id: \.self) { time in
                Text("\(Image(systemName: time.icon)) \(time.rawValue)").tag(time)
            }
        }
        .pickerStyle(.segmented).labelsHidden().controlSize(.large)
    }

    private var field: some View {
        HStack(spacing: 7) {
            Image(systemName: "person").foregroundStyle(.secondary)
            TextField("Your name", text: $greeting.name)
                .textFieldStyle(.plain).focused($editing)
                .onChange(of: greeting.name) {
                    greeting.name = String(greeting.name.filter { !$0.isNewline }.prefix(28))
                }
            if !greeting.name.isEmpty {
                Button("Clear name", systemImage: "xmark.circle.fill") {
                    greeting.name = ""
                    editing = true
                }
                .labelStyle(.iconOnly).buttonStyle(.plain).foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 10).frame(height: 32)
        .background(.quaternary.opacity(0.45), in: .rect(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(
            editing ? Color.accentColor : Color.primary.opacity(0.1), lineWidth: editing ? 2 : 1))
    }

    private var model: some View {
        Button(action: settings) {
            HStack(spacing: 10) {
                if setup.busy { ProgressView().controlSize(.small) }
                else { Image(systemName: "cpu") }
                Text(setup.busy ? setup.progress : ready ? setup.summary : "This Mac, your server or a cloud provider")
                    .lineLimit(1).truncationMode(.middle)
                Spacer()
                Text("Model Settings").foregroundStyle(Color.accentColor)
                Image(systemName: "chevron.right").font(.caption)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).foregroundStyle(.secondary).padding(.horizontal, 6)
        .help("Choose where your agent runs (⌘,)")
    }

    private func settings() {
        NSApp.sendAction(#selector(AppDelegate.showSettings(_:)), to: nil, from: nil)
    }
}
