import Client
import SwiftUI

/// Shared by the welcome page and Settings, so closing the window does
/// not interrupt a download.
@MainActor @Observable
final class ModelSetup {
    struct Model: Decodable {
        let name, title: String
        let bytes: Int64?
    }

    struct Provider: Decodable, Identifiable {
        let id, name: String
        let hasKey: Bool
        let models: [Model]
    }

    struct Status: Decodable {
        let choices: [Provider]
        let provider, model: String
        let url, served: String?
        let first: Bool
    }

    private struct Request: Encodable {
        let action, provider, model, url, key: String
        let reuse: Bool
    }

    private struct Reply: Decodable {
        let error: String?
        let models: [String]?
        let done, total: Int64?
    }

    private let core: Core
    private(set) var status: Status?
    private(set) var provider = "local"
    private(set) var models: [String] = []
    private(set) var error: String?
    private(set) var progress = ""
    private(set) var fraction: Double?
    private(set) var saved = false
    private var task: Task<Void, Never>?
    var model = "" { didSet { saved = false } }
    var url = "" {
        didSet {
            key = ""
            reuse = false
        }
    }
    var key = "" { didSet { reset() } }
    var reuse = false { didSet { reset() } }

    init(core: Core) { self.core = core }

    var busy: Bool { task != nil }
    var location: String {
        switch provider {
        case "local", "endpoint": provider
        default: "cloud"
        }
    }
    var cloud: [Provider] {
        status?.choices.filter { $0.id != "local" && $0.id != "endpoint" } ?? []
    }
    var choice: Provider? { status?.choices.first { $0.id == provider } }
    var bytes: Int64? { choice?.models.first { $0.name == model }?.bytes }
    var summary: String {
        guard let status, !status.first else { return "Set Up a Model…" }
        if status.provider == "endpoint", let url = status.url {
            return "\(status.served ?? "Server") · \(url)"
        }
        let name = status.choices.first { $0.id == status.provider }?.name ?? status.provider
        return "\(status.model) · \(name)"
    }

    func choose(_ id: String) {
        provider = id
        url = status?.url ?? "http://localhost:8080"
        reuse = id == "endpoint" && choice?.hasKey == true && status?.url == url
        model = id == "endpoint" ? "" :
            (id == status?.provider ? status?.model : choice?.models.first?.name) ?? ""
    }

    private func reset() {
        saved = false
        error = nil
        models = []
        if provider == "endpoint" { model = "" }
    }

    func cancel() { task?.cancel() }

    func run(_ action: String) {
        guard !busy else { return }
        saved = false
        error = nil
        fraction = nil
        progress = action == "discover" ? "Finding models…" : "Checking settings…"
        let request = Request(action: action, provider: provider, model: model,
                              url: url, key: key, reuse: reuse)
        task = Task {
            defer { task = nil }
            do {
                let data = try await core.setup(JSONEncoder().encode(request)) { data in
                    if let reply = try? JSONDecoder().decode(Reply.self, from: data),
                        let done = reply.done
                    {
                        await self.downloading(done, of: reply.total)
                    }
                }
                let reply = try JSONDecoder().decode(Reply.self, from: data)
                if let problem = reply.error {
                    error = problem
                } else if let names = reply.models {
                    models = names
                    model = names.first { $0 == status?.served } ?? names.first ?? ""
                } else {
                    let state = try JSONDecoder().decode(Status.self, from: data)
                    status = state
                    choose(state.provider)
                    saved = action == "save"
                }
            } catch {
                self.error = Task.isCancelled ? "Stopped. You can resume the download." :
                    "Couldn’t read model settings. Try again."
            }
        }
    }

    private func downloading(_ done: Int64, of total: Int64?) {
        progress = "Downloading " + ByteCountFormatter.string(fromByteCount: done, countStyle: .file)
        if let total, total > 0 {
            fraction = min(1, Double(done) / Double(total))
            progress += " · \(100 * done / total)%"
        }
    }
}

struct ModelForm: View {
    @Bindable var setup: ModelSetup

    private var canSave: Bool {
        guard !setup.model.isEmpty, !setup.saved else { return false }
        return setup.location != "cloud" || setup.choice?.hasKey == true
            || !setup.key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        Section {
            if let choice = setup.choice {
                Group {
                    Picker("Run the agent", selection: Binding(
                        get: { setup.location },
                        set: { id in
                            if id == "cloud" {
                                let current = setup.cloud.first { $0.id == setup.status?.provider }
                                if let provider = current ?? setup.cloud.first { setup.choose(provider.id) }
                            } else {
                                setup.choose(id)
                            }
                        })
                    ) {
                        Text("\(Image(systemName: "laptopcomputer")) This Mac").tag("local")
                        Text("\(Image(systemName: "server.rack")) Server").tag("endpoint")
                        Text("\(Image(systemName: "cloud")) Cloud").tag("cloud")
                    }
                    .labelsHidden().pickerStyle(.segmented).controlSize(.large)
                    if choice.id == "endpoint" {
                        server(choice)
                    } else {
                        if setup.location == "cloud" {
                            Picker("Provider", selection: Binding(
                                get: { setup.provider }, set: { setup.choose($0) })
                            ) {
                                ForEach(setup.cloud) { Text($0.name).tag($0.id) }
                            }
                        }
                        Picker("Model", selection: $setup.model) {
                            ForEach(choice.models, id: \.name) { Text($0.title).tag($0.name) }
                        }
                        if let bytes = setup.bytes {
                            Label(bytes == 0 ? "Already downloaded" :
                                "\(ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)) from Hugging Face",
                                systemImage: bytes == 0 ? "checkmark.circle" : "arrow.down.circle")
                            Text("Runs on this Mac. No API key needed.").foregroundStyle(.secondary)
                        } else {
                            SecureField(choice.hasKey ? "API key (blank keeps existing)" : "API key",
                                        text: $setup.key)
                            Text("Requests and relevant code go to \(choice.name). The first request tests your key.")
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .disabled(setup.busy)
            }
            if setup.busy {
                if let fraction = setup.fraction { ProgressView(value: fraction) }
                HStack {
                    if setup.fraction == nil { ProgressView().controlSize(.small) }
                    Text(setup.progress)
                    Spacer()
                    if setup.provider == "local", setup.status != nil {
                        Button("Stop", action: setup.cancel)
                    }
                }
            } else if setup.status == nil {
                Button("Retry") { setup.run("status") }
            } else {
                HStack {
                    if setup.saved {
                        Label("Saved for new requests", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    }
                    Spacer()
                    if setup.saved {
                        Button("Done") { NSApp.keyWindow?.performClose(nil) }
                            .keyboardShortcut(.defaultAction)
                    } else {
                        Button((setup.bytes ?? 0) > 0 ? "Download & Use" : "Use Model") {
                            setup.run("save")
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(!canSave)
                    }
                }
            }
            if let error = setup.error {
                Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.red)
            }
        } header: {
            Text("Agent model")
        } footer: {
            Text("The app and CLI share model settings and private key files. Existing sessions keep their model.")
        }
    }

    @ViewBuilder private func server(_ choice: ModelSetup.Provider) -> some View {
        TextField("OpenAI-compatible URL", text: $setup.url)
        if choice.hasKey && setup.status?.url == setup.url {
            Toggle("Use saved server key", isOn: $setup.reuse)
        }
        if !setup.reuse { SecureField("API key (optional)", text: $setup.key) }
        Button("Find Models") { setup.run("discover") }.disabled(setup.url.isEmpty)
        if !setup.models.isEmpty {
            Picker("Model", selection: $setup.model) {
                ForEach(setup.models, id: \.self) { Text($0).tag($0) }
            }
        }
        Text("Enter the base URL of llama.cpp, vLLM or another server. Requests and relevant code go to this server.")
            .foregroundStyle(.secondary)
    }
}
